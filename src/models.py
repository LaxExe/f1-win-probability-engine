"""Models and race-level probability normalization for the F1 Win-Probability Engine.

Models implemented:
1. GridBaselineModel: empirical win rate by starting grid position (with additive smoothing).
2. LogisticWinModel: standardized features + L2-regularized binary logistic regression,
   normalized within each race.
3. ConditionalLogitWinModel: race-level softmax (Plackett-Luce / McFadden conditional logit)
   that directly optimizes race-level winner cross-entropy with L2 regularization.
4. LightGBMWinModel: shallow, strongly regularized gradient-boosted trees with early stopping
   on the latest held-out season inside the training window.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import PROBABILITY_FLOOR
from src.features import ALL_FEATURE_COLS, CORE_FEATURE_COLS, WEATHER_FEATURE_COLS

LINEAR_FEATURE_COLS: list[str] = CORE_FEATURE_COLS + WEATHER_FEATURE_COLS
TREE_FEATURE_COLS: list[str] = ALL_FEATURE_COLS


def normalize_race_probabilities(
    df: pd.DataFrame,
    raw_scores: np.ndarray | pd.Series,
    floor: float = PROBABILITY_FLOOR,
    group_cols: tuple[str, str] = ("season", "round"),
) -> np.ndarray:
    """Floor raw non-negative scores and normalize within each race so probabilities sum to 1.0."""
    scores = np.asarray(raw_scores, dtype=float)
    scores = np.where(np.isfinite(scores), scores, 0.0)
    scores = np.maximum(scores, floor)

    temp = pd.DataFrame(
        {
            "g0": df[group_cols[0]].values,
            "g1": df[group_cols[1]].values,
            "score": scores,
        }
    )
    sums = temp.groupby(["g0", "g1"])["score"].transform("sum").values
    return scores / sums


def softmax_within_race(
    df: pd.DataFrame,
    logits: np.ndarray,
    floor: float = PROBABILITY_FLOOR,
    group_cols: tuple[str, str] = ("season", "round"),
) -> np.ndarray:
    """Apply numerically stable softmax within each race, then floor & renormalize."""
    logits = np.asarray(logits, dtype=float)
    probs = np.zeros_like(logits, dtype=float)
    for _, idx in df.groupby([group_cols[0], group_cols[1]]).groups.items():
        pos = df.index.get_indexer(idx)
        z = logits[pos]
        z = z - np.max(z)
        p = np.exp(z)
        p = p / np.sum(p)
        p = np.maximum(p, floor)
        p = p / np.sum(p)
        probs[pos] = p
    return probs


class GridBaselineModel:
    """Lookup-table baseline: historical win rate by starting grid position."""

    def __init__(self, smoothing_alpha: float = 0.25, floor: float = PROBABILITY_FLOOR) -> None:
        self.smoothing_alpha = smoothing_alpha
        self.floor = floor
        self.grid_win_rates_: dict[int, float] = {}
        self.default_rate_: float = 0.005

    def fit(self, train_df: pd.DataFrame) -> "GridBaselineModel":
        stats = train_df.groupby(train_df["grid"].round().astype(int))["won"].agg(["sum", "count"])
        total_starts = stats["count"].sum()
        self.grid_win_rates_ = {
            int(grid): float(
                (row["sum"] + self.smoothing_alpha * 0.05) / (row["count"] + self.smoothing_alpha)
            )
            for grid, row in stats.iterrows()
        }
        self.default_rate_ = float(
            max(self.floor, (self.smoothing_alpha * 0.05) / max(1.0, total_starts / 20.0))
        )
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        grids = df["grid"].fillna(20).round().astype(int).values
        raw = np.array([self.grid_win_rates_.get(int(g), self.default_rate_) for g in grids], dtype=float)
        return normalize_race_probabilities(df, raw, floor=self.floor)


class LogisticWinModel:
    """Standardized L2-regularized binary Logistic Regression, normalized per race."""

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        c_reg: float = 0.25,
        floor: float = PROBABILITY_FLOOR,
    ) -> None:
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(CORE_FEATURE_COLS)
        self.c_reg = c_reg
        self.floor = floor
        self.pipeline_: Pipeline | None = None

    def fit(self, train_df: pd.DataFrame) -> "LogisticWinModel":
        X = train_df[self.feature_cols].astype(float).values
        y = train_df["won"].astype(int).values
        self.pipeline_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=self.c_reg, max_iter=1000, solver="lbfgs")),
            ]
        )
        self.pipeline_.fit(X, y)
        return self

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.pipeline_ is not None, "Model must be fitted first"
        X = df[self.feature_cols].astype(float).values
        return self.pipeline_.predict_proba(X)[:, 1]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_proba(df)
        return normalize_race_probabilities(df, raw, floor=self.floor)

    def feature_importance(self) -> pd.Series:
        assert self.pipeline_ is not None
        coefs = self.pipeline_.named_steps["clf"].coef_[0]
        return pd.Series(coefs, index=self.feature_cols).reindex(
            pd.Series(np.abs(coefs), index=self.feature_cols).sort_values(ascending=False).index
        )


class ConditionalLogitWinModel:
    """Race-level softmax (conditional logit / Plackett-Luce) model.

    Directly minimizes mean race-level winner cross-entropy:
        L(w) = (1/R) * sum_{r=1..R} [ logsumexp(X_r @ w) - (X_r[winner_r] @ w) ] + (l2/2) * ||w||^2
    Because every race produces exactly one winner out of ~20 competing drivers, this
    aligns the training loss directly with our evaluation metric (winner log loss).
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        l2_reg: float = 0.08,
        floor: float = PROBABILITY_FLOOR,
    ) -> None:
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(CORE_FEATURE_COLS)
        self.l2_reg = l2_reg
        self.floor = floor
        self.imputer_: SimpleImputer | None = None
        self.scaler_: StandardScaler | None = None
        self.weights_: np.ndarray | None = None

    def fit(self, train_df: pd.DataFrame) -> "ConditionalLogitWinModel":
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()

        X_raw = train_df[self.feature_cols].astype(float).values
        X = self.scaler_.fit_transform(self.imputer_.fit_transform(X_raw))
        y = train_df["won"].astype(int).values

        # Pre-slice race arrays for fast L-BFGS optimization
        race_slices: list[tuple[np.ndarray, int]] = []
        for _, idx in train_df.groupby(["season", "round"]).groups.items():
            pos = train_df.index.get_indexer(idx)
            winners = np.where(y[pos] == 1)[0]
            if len(winners) == 1:
                race_slices.append((X[pos], int(winners[0])))

        n_races = max(1, len(race_slices))
        n_features = X.shape[1]

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            total_loss = 0.0
            grad = np.zeros(n_features, dtype=float)
            for X_r, win_i in race_slices:
                scores = X_r @ w
                lse = logsumexp(scores)
                probs = np.exp(scores - lse)
                total_loss += lse - scores[win_i]
                # Gradient of logsumexp(X_r w) - X_r[win_i] w is X_r^T (probs - e_win)
                probs[win_i] -= 1.0
                grad += X_r.T @ probs

            loss = total_loss / n_races + 0.5 * self.l2_reg * float(np.dot(w, w))
            grad = grad / n_races + self.l2_reg * w
            return float(loss), grad

        res = minimize(
            loss_and_grad,
            x0=np.zeros(n_features, dtype=float),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 500},
        )
        self.weights_ = res.x
        return self

    def predict_logits(self, df: pd.DataFrame) -> np.ndarray:
        assert self.imputer_ is not None and self.scaler_ is not None and self.weights_ is not None
        X_raw = df[self.feature_cols].astype(float).values
        X = self.scaler_.transform(self.imputer_.transform(X_raw))
        return X @ self.weights_

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        logits = self.predict_logits(df)
        return softmax_within_race(df, logits, floor=self.floor)

    def feature_importance(self) -> pd.Series:
        assert self.weights_ is not None
        s = pd.Series(self.weights_, index=self.feature_cols)
        return s.reindex(s.abs().sort_values(ascending=False).index)


class LightGBMWinModel:
    """Shallow, strongly regularized LightGBM binary classifier with race-level normalization.

    Uses the latest season inside the training window for early stopping (never peeking at
    the test season), which prevents overfitting on ~200-270 races.
    """

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        floor: float = PROBABILITY_FLOOR,
        random_state: int = 42,
    ) -> None:
        self.feature_cols = list(feature_cols) if feature_cols is not None else list(CORE_FEATURE_COLS)
        self.floor = floor
        self.random_state = random_state
        self.model_: lgb.LGBMClassifier | None = None

    def fit(self, train_df: pd.DataFrame) -> "LightGBMWinModel":
        seasons = sorted(train_df["season"].unique())
        params = dict(
            objective="binary",
            boosting_type="gbdt",
            n_estimators=400,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=45,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=self.random_state,
            verbose=-1,
            n_jobs=1,
        )

        # Reserve the most recent training season for early stopping when >= 3 seasons exist
        if len(seasons) >= 3:
            val_season = seasons[-1]
            tr = train_df[train_df["season"] < val_season]
            va = train_df[train_df["season"] == val_season]
            X_tr = tr[self.feature_cols].astype(float)
            y_tr = tr["won"].astype(int)
            X_va = va[self.feature_cols].astype(float)
            y_va = va["won"].astype(int)

            temp_model = lgb.LGBMClassifier(**params)
            temp_model.fit(
                X_tr,
                y_tr,
                eval_X=X_va,
                eval_y=y_va,
                callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
            )
            best_iter = max(25, int(temp_model.best_iteration_ or 80))

            # Refit on ALL training seasons using the early-stopped tree count
            params["n_estimators"] = best_iter
            self.model_ = lgb.LGBMClassifier(**params)
            self.model_.fit(
                train_df[self.feature_cols].astype(float),
                train_df["won"].astype(int),
            )
        else:
            params["n_estimators"] = 80
            self.model_ = lgb.LGBMClassifier(**params)
            self.model_.fit(
                train_df[self.feature_cols].astype(float),
                train_df["won"].astype(int),
            )
        return self

    def predict_raw_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.model_ is not None, "Model must be fitted first"
        X = df[self.feature_cols].astype(float)
        return self.model_.predict_proba(X)[:, 1]

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_proba(df)
        return normalize_race_probabilities(df, raw, floor=self.floor)

    def feature_importance(self) -> pd.Series:
        assert self.model_ is not None
        gains = self.model_.booster_.feature_importance(importance_type="gain")
        s = pd.Series(gains, index=self.feature_cols)
        return s.sort_values(ascending=False)


class TemperatureCalibratedModel:
    """Single-parameter Platt/temperature scaling fitted on held-out validation seasons.

    Why temperature scaling instead of isotonic regression?
    With ~20-40 validation races, isotonic regression overfits to jagged step functions.
    Temperature scaling adjusts sharpness via a single scalar T > 0:
        p_cal_i = softmax(log(p_i) / T)
    fitted by minimizing race-level winner log loss on the most recent 2 seasons inside
    the training window (using out-of-fold walk-forward predictions so T never sees
    in-sample overconfidence). After fitting T, the base model is refit on all training data.
    """

    def __init__(
        self,
        base_factory,
        val_seasons_count: int = 2,
        floor: float = PROBABILITY_FLOOR,
    ) -> None:
        self.base_factory = base_factory
        self.val_seasons_count = val_seasons_count
        self.floor = floor
        self.temperature_: float = 1.0
        self.base_model_ = None

    def fit(self, train_df: pd.DataFrame) -> "TemperatureCalibratedModel":
        seasons = sorted(train_df["season"].unique())
        oof_frames: list[pd.DataFrame] = []

        # Collect strictly out-of-sample validation predictions from the last K training seasons
        if len(seasons) >= self.val_seasons_count + 2:
            val_seasons = seasons[-self.val_seasons_count :]
            for vs in val_seasons:
                tr = train_df[train_df["season"] < vs]
                va = train_df[train_df["season"] == vs].copy()
                if tr.empty or va.empty:
                    continue
                m = self.base_factory().fit(tr)
                va["raw_p"] = m.predict_proba(va)
                oof_frames.append(va[["season", "round", "won", "raw_p"]])

        if oof_frames:
            oof = pd.concat(oof_frames, ignore_index=True)
            races = []
            for _, grp in oof.groupby(["season", "round"]):
                won = grp["won"].values.astype(int)
                if won.sum() == 1:
                    logp = np.log(np.clip(grp["raw_p"].values, 1e-12, 1.0))
                    win_idx = int(np.where(won == 1)[0][0])
                    races.append((logp, win_idx))

            if races:
                def nll(log_temp: np.ndarray) -> float:
                    temp = float(np.exp(log_temp[0]))
                    total = 0.0
                    for lp, wi in races:
                        scaled = lp / temp
                        total += float(logsumexp(scaled) - scaled[wi])
                    # Mild prior keeping temperature in a sensible range [0.5, 2.5]
                    return total / len(races) + 0.01 * float(log_temp[0] ** 2)

                res = minimize(nll, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-0.7, 0.9)])
                self.temperature_ = float(np.exp(res.x[0]))

        # Refit base model on all training data
        self.base_model_ = self.base_factory().fit(train_df)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.base_model_ is not None
        base_p = self.base_model_.predict_proba(df)
        log_p = np.log(np.clip(base_p, 1e-12, 1.0))
        return softmax_within_race(df, log_p / self.temperature_, floor=self.floor)


class EnsembleWinModel:
    """Calibrated blend of Logistic Regression (linear) and LightGBM (non-linear trees).

    Combines calibrated race probabilities 50/50 and renormalizes, reducing variance on
    small F1 sample sizes (~20-24 races per season).
    """

    def __init__(
        self,
        linear_cols: list[str] | None = None,
        tree_cols: list[str] | None = None,
        lgbm_weight: float = 0.55,
        floor: float = PROBABILITY_FLOOR,
    ) -> None:
        self.linear_cols = list(linear_cols) if linear_cols is not None else list(LINEAR_FEATURE_COLS)
        self.tree_cols = list(tree_cols) if tree_cols is not None else list(TREE_FEATURE_COLS)
        self.lgbm_weight = lgbm_weight
        self.floor = floor
        self.linear_model_: TemperatureCalibratedModel | None = None
        self.tree_model_: TemperatureCalibratedModel | None = None

    def fit(self, train_df: pd.DataFrame) -> "EnsembleWinModel":
        l_cols = [c for c in self.linear_cols if c in train_df.columns]
        t_cols = [c for c in self.tree_cols if c in train_df.columns]
        # Logistic Regression is already well-calibrated (ECE ~0.006); LightGBM benefits
        # from validation-season temperature scaling to smooth tree confidence.
        self.linear_model_ = LogisticWinModel(feature_cols=l_cols, floor=self.floor).fit(train_df)
        self.tree_model_ = TemperatureCalibratedModel(
            lambda: LightGBMWinModel(feature_cols=t_cols, floor=self.floor),
            floor=self.floor,
        ).fit(train_df)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self.linear_model_ is not None and self.tree_model_ is not None
        p_lin = self.linear_model_.predict_proba(df)
        p_tree = self.tree_model_.predict_proba(df)
        blended = (1.0 - self.lgbm_weight) * p_lin + self.lgbm_weight * p_tree
        return normalize_race_probabilities(df, blended, floor=self.floor)

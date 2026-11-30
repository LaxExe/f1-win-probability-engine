"""Walk-forward evaluation harness, scoring metrics, model comparison, and calibration plots.

Why walk-forward instead of random train/test splits?
Random splits let the model train on Race 10 of 2024 and predict Race 4 of 2024, leaking
which team had the fastest car that season. Walk-forward trains strictly on seasons < Y
and evaluates on season Y, mirroring real-world forecasting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FEATURES_PATH, FIGURES_DIR, REPORTS_DIR
from src.features import ALL_FEATURE_COLS, CORE_FEATURE_COLS, FEATURE_GROUPS, WEATHER_FEATURE_COLS
from src.models import (
    ConditionalLogitWinModel,
    EnsembleWinModel,
    GridBaselineModel,
    LightGBMWinModel,
    LINEAR_FEATURE_COLS,
    LogisticWinModel,
    TREE_FEATURE_COLS,
    TemperatureCalibratedModel,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        count = mask.sum()
        if count > 0:
            avg_conf = y_prob[mask].mean()
            avg_acc = y_true[mask].mean()
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_predictions(pred_df: pd.DataFrame, prob_col: str = "win_probability") -> dict[str, float]:
    """Compute race-level win-probability metrics."""
    eps = 1e-15
    winner_losses: list[float] = []
    race_briers: list[float] = []
    top1_hits: list[int] = []
    top3_hits: list[int] = []

    for (_, _), grp in pred_df.groupby(["season", "round"]):
        probs = np.clip(grp[prob_col].values.astype(float), eps, 1.0)
        won = grp["won"].values.astype(int)
        if won.sum() != 1:
            continue

        winner_prob = float(probs[won == 1][0])
        winner_losses.append(-np.log(winner_prob))
        race_briers.append(float(np.sum((probs - won) ** 2)))

        order = np.argsort(-probs)
        top1_hits.append(int(won[order[0]] == 1))
        top3_hits.append(int(np.any(won[order[:3]] == 1)))

    return {
        "n_races": len(winner_losses),
        "winner_log_loss": float(np.mean(winner_losses)) if winner_losses else np.nan,
        "brier_score": float(np.mean(race_briers)) if race_briers else np.nan,
        "top1_accuracy": float(np.mean(top1_hits)) if top1_hits else np.nan,
        "top3_accuracy": float(np.mean(top3_hits)) if top3_hits else np.nan,
        "ece": compute_ece(pred_df["won"].values.astype(float), pred_df[prob_col].values.astype(float)),
    }


def walk_forward_evaluate(
    df: pd.DataFrame,
    model_factory: Callable[[], Any],
    test_seasons: list[int],
    min_train_season: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Run expanding/windowed walk-forward evaluation across test_seasons."""
    all_preds: list[pd.DataFrame] = []
    season_rows: list[dict[str, Any]] = []

    for test_season in test_seasons:
        train_mask = df["season"] < test_season
        if min_train_season is not None:
            train_mask &= df["season"] >= min_train_season
        train_df = df[train_mask].copy()
        test_df = df[df["season"] == test_season].copy()

        if train_df.empty or test_df.empty:
            continue

        model = model_factory()
        model.fit(train_df)
        test_df["win_probability"] = model.predict_proba(test_df)
        all_preds.append(test_df)

        metrics = evaluate_predictions(test_df)
        metrics["season"] = test_season
        season_rows.append(metrics)

    pred_df = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    per_season_df = pd.DataFrame(season_rows)
    aggregate = evaluate_predictions(pred_df) if not pred_df.empty else {}
    return pred_df, per_season_df, aggregate


def run_model_comparison(
    df: pd.DataFrame,
    test_seasons: list[int],
    feature_cols: list[str] | None = None,
    min_train_season: int | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compare Baseline, uncalibrated ML models, calibrated ML models, and Ensemble."""
    lin_cols = [c for c in (feature_cols or LINEAR_FEATURE_COLS) if c in df.columns]
    tree_cols = [c for c in (feature_cols or TREE_FEATURE_COLS) if c in df.columns]

    factories: dict[str, Callable[[], Any]] = {
        "Grid Baseline": lambda: GridBaselineModel(),
        "Logistic Regression (raw)": lambda: LogisticWinModel(feature_cols=lin_cols),
        "Logistic Regression (calibrated)": lambda: TemperatureCalibratedModel(
            lambda: LogisticWinModel(feature_cols=lin_cols)
        ),
        "Conditional Logit (raw)": lambda: ConditionalLogitWinModel(feature_cols=lin_cols),
        "Conditional Logit (calibrated)": lambda: TemperatureCalibratedModel(
            lambda: ConditionalLogitWinModel(feature_cols=lin_cols)
        ),
        "LightGBM (raw)": lambda: LightGBMWinModel(feature_cols=tree_cols),
        "LightGBM (calibrated)": lambda: TemperatureCalibratedModel(
            lambda: LightGBMWinModel(feature_cols=tree_cols)
        ),
        "Ensemble (Calibrated LogReg + LGBM)": lambda: EnsembleWinModel(
            linear_cols=lin_cols, tree_cols=tree_cols
        ),
    }

    rows: list[dict[str, Any]] = []
    preds_map: dict[str, pd.DataFrame] = {}

    for name, factory in factories.items():
        pred_df, _, agg = walk_forward_evaluate(
            df, factory, test_seasons=test_seasons, min_train_season=min_train_season
        )
        preds_map[name] = pred_df
        rows.append({"model": name, **agg})

    return pd.DataFrame(rows), preds_map


def run_feature_ablation(
    df: pd.DataFrame,
    test_seasons: list[int],
    groups: dict[str, list[str]] | None = None,
    min_train_season: int | None = None,
) -> pd.DataFrame:
    """Leave-one-group-out ablation study using ConditionalLogitWinModel.

    Positive `delta_log_loss` when removing a group means that group HELPS (removing it
    makes log loss worse). Negative delta means removing it improved or did not hurt log loss.
    """
    grp_map = groups if groups is not None else FEATURE_GROUPS
    all_cols = [c for cols in grp_map.values() for c in cols if c in df.columns]

    _, _, full_agg = walk_forward_evaluate(
        df,
        lambda: ConditionalLogitWinModel(feature_cols=all_cols),
        test_seasons=test_seasons,
        min_train_season=min_train_season,
    )
    base_ll = full_agg["winner_log_loss"]

    rows = [
        {
            "removed_group": "NONE (Full Model)",
            "n_features": len(all_cols),
            "winner_log_loss": base_ll,
            "delta_log_loss": 0.0,
            "brier_score": full_agg["brier_score"],
            "top1_accuracy": full_agg["top1_accuracy"],
        }
    ]

    for g_name, g_cols in grp_map.items():
        kept = [c for c in all_cols if c not in g_cols]
        if not kept:
            continue
        _, _, agg = walk_forward_evaluate(
            df,
            lambda cols=kept: ConditionalLogitWinModel(feature_cols=cols),
            test_seasons=test_seasons,
            min_train_season=min_train_season,
        )
        rows.append(
            {
                "removed_group": f"- {g_name}",
                "n_features": len(kept),
                "winner_log_loss": agg["winner_log_loss"],
                "delta_log_loss": agg["winner_log_loss"] - base_ll,
                "brier_score": agg["brier_score"],
                "top1_accuracy": agg["top1_accuracy"],
            }
        )

    return pd.DataFrame(rows).sort_values("delta_log_loss", ascending=False).reset_index(drop=True)


def plot_calibration_curve(
    preds_by_model: dict[str, pd.DataFrame],
    save_path: Path | None = None,
    prob_col: str = "win_probability",
) -> Path:
    """Plot reliability diagram comparing predicted probabilities vs observed win rates."""
    if save_path is None:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        save_path = FIGURES_DIR / "calibration_curve.png"
    else:
        save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 7.0), gridspec_kw={"height_ratios": [3, 1]}, sharex=True
    )
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect calibration")

    edges = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0])

    for name, pdf in preds_by_model.items():
        y_true = pdf["won"].values.astype(float)
        y_prob = pdf[prob_col].values.astype(float)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
            if mask.sum() >= 5:
                xs.append(y_prob[mask].mean())
                ys.append(y_true[mask].mean())
        ax1.plot(xs, ys, marker="o", linewidth=2, label=name)
        ax2.hist(y_prob, bins=25, range=(0, 1), alpha=0.30, label=name)

    ax1.set_ylabel("Observed win frequency")
    ax1.set_title("F1 Win-Probability Calibration (Walk-Forward Held-Out Seasons)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Predicted win probability")
    ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    df = pd.read_parquet(FEATURES_PATH)
    test_seasons = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    comp_df, preds_map = run_model_comparison(df, test_seasons=test_seasons)
    print("=== Walk-Forward Model Comparison: Raw vs Calibrated (2019-2026) ===")
    print(comp_df.to_string(index=False))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # Plot key models cleanly on the final calibration chart
    plot_models = {
        "Grid Baseline": preds_map["Grid Baseline"],
        "Logistic Reg (cal)": preds_map["Logistic Regression (calibrated)"],
        "LightGBM (cal)": preds_map["LightGBM (calibrated)"],
        "Ensemble (cal)": preds_map["Ensemble (Calibrated LogReg + LGBM)"],
    }
    plot_path = plot_calibration_curve(plot_models, FIGURES_DIR / "final_calibration.png")
    print(f"\nSaved final calibration plot to {plot_path}")

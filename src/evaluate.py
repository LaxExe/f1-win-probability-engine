"""Walk-forward evaluation harness, scoring metrics, and calibration diagnostics.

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

from src.config import FIGURES_DIR, RACE_DRIVER_PATH
from src.models import GridBaselineModel


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return np.nan
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = mask.sum()
        if count > 0:
            avg_conf = y_prob[mask].mean()
            avg_acc = y_true[mask].mean()
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_predictions(pred_df: pd.DataFrame, prob_col: str = "win_probability") -> dict[str, float]:
    """Compute race-level win-probability metrics.

    Metrics:
    - winner_log_loss: Mean -log(p_winner) across races. Proper scoring rule for choosing
      1 winner out of ~20 drivers. Lower is better (uniform 1/20 guessing = ln(20) ≈ 2.996).
    - brier_score: Mean race-level multiclass Brier score sum_i (p_i - y_i)^2. Lower is better.
    - top1_accuracy: Fraction of races where the highest-probability driver won.
    - top3_accuracy: Fraction of races where the winner was among the top 3 probabilities.
    - ece: Expected Calibration Error across all driver-race predictions.
    """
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
    """Run expanding/windowed walk-forward evaluation across test_seasons.

    For each test season Y:
      train = df[season < Y] (and >= min_train_season if provided)
      test  = df[season == Y]
    """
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


def plot_calibration_curve(
    preds_by_model: dict[str, pd.DataFrame],
    save_path: Path | None = None,
    n_bins: int = 8,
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

    # Use quantile-ish or focused edges since most F1 probabilities sit in [0, 0.7]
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
        ax2.hist(y_prob, bins=25, range=(0, 1), alpha=0.35, label=name)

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
    df = pd.read_parquet(RACE_DRIVER_PATH)
    test_seasons = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
    pred_df, per_season, agg = walk_forward_evaluate(
        df, lambda: GridBaselineModel(), test_seasons=test_seasons
    )
    print("=== Grid Baseline Walk-Forward (2019-2026) ===")
    print(per_season[["season", "n_races", "winner_log_loss", "brier_score", "top1_accuracy", "top3_accuracy"]].to_string(index=False))
    print("\nAggregate:", agg)
    plot_path = plot_calibration_curve({"Grid Baseline": pred_df}, FIGURES_DIR / "baseline_calibration.png")
    print(f"Saved calibration plot to {plot_path}")

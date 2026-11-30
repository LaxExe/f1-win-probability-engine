"""Models and race-level probability normalization for the F1 Win-Probability Engine.

Every model produces a score per (race, driver) row, which is then floored and
normalized within each race so all drivers on the grid sum to exactly 1.0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PROBABILITY_FLOOR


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
    probs = scores / sums
    return probs


class GridBaselineModel:
    """Lookup-table baseline: historical win rate by starting grid position.

    Uses light additive smoothing (alpha) so back-of-the-grid positions with zero
    historical wins still receive a small non-zero probability rather than -inf log loss.
    """

    def __init__(self, smoothing_alpha: float = 0.25, floor: float = PROBABILITY_FLOOR) -> None:
        self.smoothing_alpha = smoothing_alpha
        self.floor = floor
        self.grid_win_rates_: dict[int, float] = {}
        self.default_rate_: float = 0.005

    def fit(self, train_df: pd.DataFrame) -> "GridBaselineModel":
        stats = train_df.groupby(train_df["grid"].round().astype(int))["won"].agg(["sum", "count"])
        total_starts = stats["count"].sum()
        # Smooth toward a tiny uniform prior (~1/20 of a race)
        self.grid_win_rates_ = {
            int(grid): float((row["sum"] + self.smoothing_alpha * 0.05) / (row["count"] + self.smoothing_alpha))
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

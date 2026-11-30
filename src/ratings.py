"""Leak-free, race-by-race Elo rating system for F1 drivers and constructors.

Why Elo?
Raw average finishing position does not account for who you beat. Pairwise multi-player
Elo updates each driver/constructor rating after every race based on how their finishing
position compared to expectations against every other competitor in that race.

Leakage guarantee:
For every race, we record each competitor's rating *before* the race starts (`*_elo_pre`),
and only update the rating dictionary *after* the race's results are processed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ELO_CONSTRUCTOR_K,
    ELO_DRIVER_K,
    ELO_INITIAL_RATING,
    ELO_REG_CHANGE_REGRESSION,
    ELO_SEASON_REGRESSION,
    REG_CHANGE_SEASONS,
)


def _regress_ratings(ratings: dict[str, float], season: int) -> None:
    """Pull all ratings partially toward 1500 between seasons.

    Regulation resets (2022 ground effect, 2026 new power unit/chassis) get a stronger
    mean reversion so pre-reset dominance does not over-anchor early-season predictions.
    """
    factor = ELO_REG_CHANGE_REGRESSION if season in REG_CHANGE_SEASONS else ELO_SEASON_REGRESSION
    for entity_id, r in list(ratings.items()):
        ratings[entity_id] = r + factor * (ELO_INITIAL_RATING - r)


def _pairwise_elo_update(
    ids: list[str],
    positions: list[float],
    ratings: dict[str, float],
    k_factor: float,
) -> None:
    """Update multi-competitor Elo ratings from finishing order in a single race.

    For N competitors, we compute each competitor's average actual score vs average
    expected score across all (N - 1) head-to-head pairs, scaled by k_factor.
    """
    n = len(ids)
    if n < 2:
        return

    current = np.array([ratings.get(eid, ELO_INITIAL_RATING) for eid in ids], dtype=float)
    pos = np.array(positions, dtype=float)

    # Expected score matrix E[i, j] = 1 / (1 + 10^((R_j - R_i) / 400))
    diff = current[None, :] - current[:, None]
    expected = 1.0 / (1.0 + np.power(10.0, diff / 400.0))
    np.fill_diagonal(expected, 0.0)

    # Actual score matrix S[i, j]: 1 if i finished ahead of j, 0.5 on tie, 0 otherwise
    ahead = (pos[:, None] < pos[None, :]).astype(float)
    tied = (pos[:, None] == pos[None, :]).astype(float) * 0.5
    actual = ahead + tied
    np.fill_diagonal(actual, 0.0)

    # Average over the (N - 1) opponents so K has a consistent scale regardless of grid size
    delta = k_factor * (actual.sum(axis=1) - expected.sum(axis=1)) / (n - 1)
    for eid, old_r, d in zip(ids, current, delta):
        ratings[eid] = float(old_r + d)


def compute_elo_ratings(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    """Compute pre-race driver and constructor Elo ratings for every row in `df`.

    Returns:
        (elo_df, final_driver_ratings, final_constructor_ratings)
        where `elo_df` is aligned to `df` by `(season, round, driver_id)` and contains:
        - driver_elo_pre
        - constructor_elo_pre
        - driver_elo_rel_field
        - constructor_elo_rel_field
    """
    ordered = df.sort_values(["race_date", "season", "round", "driver_id"]).copy()

    driver_ratings: dict[str, float] = {}
    constructor_ratings: dict[str, float] = {}
    records: list[dict[str, object]] = []

    prev_season: int | None = None

    for (race_date, season, rnd), race_df in ordered.groupby(
        ["race_date", "season", "round"], sort=True
    ):
        season_int = int(season)
        if prev_season is not None and season_int != prev_season:
            _regress_ratings(driver_ratings, season_int)
            _regress_ratings(constructor_ratings, season_int)
        prev_season = season_int

        # 1. Record strictly PRE-RACE ratings before touching this race's outcomes
        d_pre = [driver_ratings.get(d, ELO_INITIAL_RATING) for d in race_df["driver_id"]]
        c_pre = [constructor_ratings.get(c, ELO_INITIAL_RATING) for c in race_df["constructor_id"]]
        d_mean = float(np.mean(d_pre))
        c_mean = float(np.mean(c_pre))

        for d_id, dr, cr in zip(race_df["driver_id"], d_pre, c_pre):
            records.append(
                {
                    "season": season_int,
                    "round": int(rnd),
                    "driver_id": d_id,
                    "driver_elo_pre": dr,
                    "constructor_elo_pre": cr,
                    "driver_elo_rel_field": dr - d_mean,
                    "constructor_elo_rel_field": cr - c_mean,
                }
            )

        # 2. Update ratings AFTER the race using finishing positions (only if completed race)
        if "finish_pos" in race_df.columns and race_df["finish_pos"].notna().all():
            _pairwise_elo_update(
                race_df["driver_id"].tolist(),
                race_df["finish_pos"].tolist(),
                driver_ratings,
                ELO_DRIVER_K,
            )
            # Constructor finishing order = best finishing car (or mean finish) per team
            team_finish = (
                race_df.groupby("constructor_id")["finish_pos"]
                .mean()
                .reset_index()
            )
            _pairwise_elo_update(
                team_finish["constructor_id"].tolist(),
                team_finish["finish_pos"].tolist(),
                constructor_ratings,
                ELO_CONSTRUCTOR_K,
            )

    elo_df = pd.DataFrame(records)
    return elo_df, driver_ratings, constructor_ratings


def get_pre_race_elo_snapshot(
    history_df: pd.DataFrame, target_season: int
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute driver and constructor Elo ratings as of the end of `history_df`,
    applying between-season regression if `target_season` is newer than the last season in history.
    """
    if history_df.empty:
        return {}, {}
    _, d_ratings, c_ratings = compute_elo_ratings(history_df)
    last_season = int(history_df["season"].max())
    if target_season > last_season:
        _regress_ratings(d_ratings, target_season)
        _regress_ratings(c_ratings, target_season)
    return d_ratings, c_ratings

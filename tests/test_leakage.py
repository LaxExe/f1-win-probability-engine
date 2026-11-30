"""Leakage tests verifying that no feature uses data from on or after the race date.

Two strong checks:
1. Outcome mutation test: scramble `finish_pos`, `points`, `won`, and `status` for a target
   race AND every subsequent race. Recompute features and assert bit-for-bit equality for
   the target race.
2. Cutoff truncation test: drop all races after the target race date and assert features
   for the target race are identical to those computed on the full dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import RACE_DRIVER_PATH
from src.features import CORE_FEATURE_COLS, WEATHER_FEATURE_COLS, build_feature_table

CHECKED_FEATURES = CORE_FEATURE_COLS + WEATHER_FEATURE_COLS


@pytest.fixture(scope="module")
def sample_seasons_df() -> pd.DataFrame:
    if not RACE_DRIVER_PATH.exists():
        pytest.skip("race_driver.parquet not built yet")
    df = pd.read_parquet(RACE_DRIVER_PATH)
    # Use 2022-2024 slice so leakage tests run fast (<2 seconds)
    return df[df["season"].isin([2022, 2023, 2024])].copy()


def test_no_future_or_same_race_outcome_leakage(sample_seasons_df: pd.DataFrame) -> None:
    baseline_feats = build_feature_table(sample_seasons_df, save_path="")

    # Pick a mid-2023 race
    target_season, target_round = 2023, 10
    target_date = baseline_feats.loc[
        (baseline_feats["season"] == target_season) & (baseline_feats["round"] == target_round),
        "race_date",
    ].iloc[0]

    # Mutate ALL race outcomes on or after target_date
    corrupted = sample_seasons_df.copy()
    mask = pd.to_datetime(corrupted["race_date"]) >= target_date
    corrupted.loc[mask, "finish_pos"] = 20 - corrupted.loc[mask, "finish_pos"] + 1
    corrupted.loc[mask, "points"] = 99.0
    corrupted.loc[mask, "won"] = 1 - corrupted.loc[mask, "won"]
    corrupted.loc[mask, "status"] = "Engine"

    corrupted_feats = build_feature_table(corrupted, save_path="")

    orig_race = (
        baseline_feats[
            (baseline_feats["season"] == target_season) & (baseline_feats["round"] == target_round)
        ]
        .sort_values("driver_id")
        .reset_index(drop=True)
    )
    corr_race = (
        corrupted_feats[
            (corrupted_feats["season"] == target_season) & (corrupted_feats["round"] == target_round)
        ]
        .sort_values("driver_id")
        .reset_index(drop=True)
    )

    for col in CHECKED_FEATURES:
        np.testing.assert_allclose(
            orig_race[col].values,
            corr_race[col].values,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"Leakage detected in feature '{col}'!",
        )


def test_truncating_future_races_produces_identical_features(sample_seasons_df: pd.DataFrame) -> None:
    full_feats = build_feature_table(sample_seasons_df, save_path="")

    target_season, target_round = 2023, 15
    target_date = full_feats.loc[
        (full_feats["season"] == target_season) & (full_feats["round"] == target_round),
        "race_date",
    ].iloc[0]

    truncated_input = sample_seasons_df[
        pd.to_datetime(sample_seasons_df["race_date"]) <= target_date
    ].copy()
    trunc_feats = build_feature_table(truncated_input, save_path="")

    orig_race = (
        full_feats[
            (full_feats["season"] == target_season) & (full_feats["round"] == target_round)
        ]
        .sort_values("driver_id")
        .reset_index(drop=True)
    )
    trunc_race = (
        trunc_feats[
            (trunc_feats["season"] == target_season) & (trunc_feats["round"] == target_round)
        ]
        .sort_values("driver_id")
        .reset_index(drop=True)
    )

    for col in CHECKED_FEATURES:
        np.testing.assert_allclose(
            orig_race[col].values,
            trunc_race[col].values,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
            err_msg=f"Future truncation changed feature '{col}'!",
        )

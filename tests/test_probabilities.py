"""Tests guaranteeing valid probability distributions for every race."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FEATURES_PATH, PROBABILITY_FLOOR, RACE_DRIVER_PATH
from src.evaluate import walk_forward_evaluate
from src.models import (
    ConditionalLogitWinModel,
    EnsembleWinModel,
    GridBaselineModel,
    LightGBMWinModel,
    LogisticWinModel,
    normalize_race_probabilities,
)


def test_normalize_race_probabilities_sums_to_one() -> None:
    df = pd.DataFrame(
        {
            "season": [2024, 2024, 2024, 2024, 2024],
            "round": [1, 1, 1, 2, 2],
            "driver_id": ["a", "b", "c", "a", "b"],
        }
    )
    raw = np.array([0.0, -5.0, 2.0, np.nan, 0.3])
    probs = normalize_race_probabilities(df, raw, floor=PROBABILITY_FLOOR)

    assert np.all(probs > 0.0)
    assert np.all(np.isfinite(probs))
    df["p"] = probs
    race_sums = df.groupby(["season", "round"])["p"].sum()
    assert np.allclose(race_sums.values, 1.0, atol=1e-6)


def test_baseline_walk_forward_probabilities_valid() -> None:
    if not RACE_DRIVER_PATH.exists():
        pytest.skip("race_driver.parquet not available")
    df = pd.read_parquet(RACE_DRIVER_PATH)
    pred_df, _, agg = walk_forward_evaluate(
        df, lambda: GridBaselineModel(), test_seasons=[2022, 2023, 2024]
    )
    assert agg["n_races"] > 50
    assert (pred_df["win_probability"] >= 0.0).all()
    assert (pred_df["win_probability"] <= 1.0).all()
    sums = pred_df.groupby(["season", "round"])["win_probability"].sum()
    assert np.allclose(sums.values, 1.0, atol=1e-6)


@pytest.mark.parametrize(
    "model_cls",
    [LogisticWinModel, ConditionalLogitWinModel, LightGBMWinModel, EnsembleWinModel],
)
def test_ml_models_produce_valid_race_probabilities(model_cls) -> None:
    if not FEATURES_PATH.exists():
        pytest.skip("race_driver_features.parquet not available")
    df = pd.read_parquet(FEATURES_PATH)
    pred_df, _, agg = walk_forward_evaluate(
        df, lambda: model_cls(), test_seasons=[2024, 2025]
    )
    assert agg["n_races"] >= 40
    assert (pred_df["win_probability"] >= 0.0).all()
    assert (pred_df["win_probability"] <= 1.0).all()
    assert np.isfinite(pred_df["win_probability"]).all()
    sums = pred_df.groupby(["season", "round"])["win_probability"].sum()
    assert np.allclose(sums.values, 1.0, atol=1e-6)

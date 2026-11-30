"""Tests for the public predict(race, date) interface."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FEATURES_PATH
from src.predict import QualifyingNotAvailableError, predict


def test_predict_past_race_returns_valid_sorted_probabilities() -> None:
    if not FEATURES_PATH.exists():
        pytest.skip("race_driver_features.parquet not built yet")
    res = predict("British Grand Prix", "2024-07-06", use_news=False)
    expected_cols = [
        "driver",
        "constructor",
        "grid",
        "model_probability",
        "news_adjustment",
        "win_probability",
    ]
    assert list(res.columns) == expected_cols
    assert len(res) >= 18
    assert np.isclose(res["win_probability"].sum(), 1.0, atol=1e-6)
    assert (res["win_probability"] >= 0.0).all()
    assert res["win_probability"].is_monotonic_decreasing


def test_predict_upcoming_race_without_qualifying_fails_loudly() -> None:
    if not FEATURES_PATH.exists():
        pytest.skip("race_driver_features.parquet not built yet")
    with pytest.raises(QualifyingNotAvailableError, match="Qualifying data"):
        predict("Abu Dhabi Grand Prix", "2026-12-05", use_news=False)

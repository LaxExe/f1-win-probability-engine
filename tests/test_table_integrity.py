"""Integrity tests for the core `race_driver` table."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import RACE_DRIVER_PATH


@pytest.fixture(scope="module")
def race_driver_df() -> pd.DataFrame:
    if not RACE_DRIVER_PATH.exists():
        pytest.skip(f"{RACE_DRIVER_PATH} not built yet")
    return pd.read_parquet(RACE_DRIVER_PATH)


def test_required_columns_exist(race_driver_df: pd.DataFrame) -> None:
    required = {
        "season",
        "round",
        "race_date",
        "circuit_id",
        "driver_id",
        "constructor_id",
        "grid",
        "quali_pos",
        "q_best_time",
        "gap_to_pole",
        "finish_pos",
        "status",
        "points",
        "won",
    }
    missing = required - set(race_driver_df.columns)
    assert not missing, f"Missing required columns: {missing}"


def test_no_duplicate_race_driver_rows(race_driver_df: pd.DataFrame) -> None:
    dupes = race_driver_df.duplicated(subset=["season", "round", "driver_id"]).sum()
    assert dupes == 0, f"Found {dupes} duplicate (season, round, driver_id) rows"


def test_exactly_one_winner_per_race(race_driver_df: pd.DataFrame) -> None:
    winners_per_race = race_driver_df.groupby(["season", "round"])["won"].sum()
    bad = winners_per_race[winners_per_race != 1]
    assert bad.empty, f"Races without exactly 1 winner: {bad.to_dict()}"


def test_won_matches_finish_pos_one(race_driver_df: pd.DataFrame) -> None:
    expected = (race_driver_df["finish_pos"] == 1).astype(int)
    assert (race_driver_df["won"] == expected).all()


def test_reasonable_grid_size_per_race(race_driver_df: pd.DataFrame) -> None:
    # Modern F1 grids are typically 18-22 cars; a couple of 2014-2015 races had 17-18 starters
    # when Marussia/Caterham went into administration, so allow 16-24 and verify median is 20.
    counts = race_driver_df.groupby(["season", "round"])["driver_id"].count()
    assert counts.min() >= 16, f"Unexpectedly small grid: {counts.idxmin()} -> {counts.min()}"
    assert counts.max() <= 24, f"Unexpectedly large grid: {counts.idxmax()} -> {counts.max()}"
    assert counts.median() == 20


def test_grid_positions_positive(race_driver_df: pd.DataFrame) -> None:
    # Pit-lane starts (raw grid=0) must have been remapped to positive numbers
    assert (race_driver_df["grid"] >= 1).all(), "Found non-positive grid position"

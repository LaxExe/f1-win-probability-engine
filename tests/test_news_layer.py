"""Tests for the capped post-model RSS news adjustment layer."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.collect_news import filter_and_deduplicate_articles
from src.config import NEWS_MAX_ABS_NUDGE
from src.news_signals import NewsSignal, apply_news_adjustments, extract_signals


def _sample_race_grid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2026, 2026, 2026, 2026],
            "round": [23, 23, 23, 23],
            "race_name": ["Abu Dhabi Grand Prix"] * 4,
            "driver_id": ["max_verstappen", "norris", "leclerc", "russell"],
            "driver_name": ["Max Verstappen", "Lando Norris", "Charles Leclerc", "George Russell"],
            "constructor_id": ["red_bull", "mclaren", "ferrari", "mercedes"],
            "constructor_name": ["Red Bull", "McLaren", "Ferrari", "Mercedes"],
            "grid": [1.0, 2.0, 8.0, 4.0],
            "quali_pos": [1.0, 2.0, 3.0, 4.0],  # Leclerc has a 5-place grid penalty already in `grid`
            "model_probability": [0.40, 0.30, 0.15, 0.15],
            "win_probability": [0.40, 0.30, 0.15, 0.15],
        }
    )


def test_no_news_reproduces_pure_model_exactly() -> None:
    df = _sample_race_grid()
    out, expl = apply_news_adjustments(df, signals=[])
    assert expl == []
    np.testing.assert_allclose(out["win_probability"].values, df["model_probability"].values, atol=1e-12)
    np.testing.assert_allclose(out["news_adjustment"].values, 0.0, atol=1e-12)


def test_news_nudge_cap_is_strictly_respected() -> None:
    df = _sample_race_grid()
    # Bombard Verstappen with 10 severe negative signals
    signals = [
        NewsSignal(
            driver_or_team="max_verstappen",
            entity_type="driver",
            signal_type="driver_health_or_replacement",
            direction=-1,
            confidence=1.0,
            source="TestFeed",
            published_at="2026-12-05T12:00:00+00:00",
            article_url=f"https://example.com/{i}",
            title=f"Verstappen illness report #{i}",
        )
        for i in range(10)
    ]
    out, _ = apply_news_adjustments(df, signals, max_abs_nudge=NEWS_MAX_ABS_NUDGE)

    # Every driver's log-odds nudge must stay within [-NEWS_MAX_ABS_NUDGE, +NEWS_MAX_ABS_NUDGE]
    assert (out["news_nudge_log_odds"].abs() <= NEWS_MAX_ABS_NUDGE + 1e-12).all()
    assert np.isclose(out["win_probability"].sum(), 1.0, atol=1e-6)
    # Verstappen's probability decreased, but by at most ~10% relative
    ver_row = out[out["driver_id"] == "max_verstappen"].iloc[0]
    assert ver_row["win_probability"] < ver_row["model_probability"]
    assert ver_row["win_probability"] / ver_row["model_probability"] >= np.exp(-NEWS_MAX_ABS_NUDGE) - 0.01


def test_no_double_counting_grid_penalty_already_in_model() -> None:
    df = _sample_race_grid()
    articles = [
        {
            "title": "Charles Leclerc hit with 5-place grid penalty for Abu Dhabi GP",
            "summary": "Ferrari driver drops from P3 to P8 after gearbox penalty.",
            "url": "https://example.com/leclerc-penalty",
            "source": "Autosport F1",
            "published_at": "2026-12-05T14:00:00+00:00",
        },
        {
            "title": "Lando Norris facing late grid penalty investigation",
            "summary": "McLaren driver could take a grid penalty before Sunday.",
            "url": "https://example.com/norris-penalty",
            "source": "BBC Sport F1",
            "published_at": "2026-12-05T15:00:00+00:00",
        },
    ]
    signals = extract_signals(articles, df)
    out, expl = apply_news_adjustments(df, signals)

    # Leclerc already has grid=8 > quali_pos=3, so his penalty nudge MUST be skipped
    lec_nudge = out.loc[out["driver_id"] == "leclerc", "news_nudge_log_odds"].iloc[0]
    assert lec_nudge == 0.0
    assert any(
        e["driver_or_team"] == "leclerc" and e.get("skipped_reason") == "grid_penalty_already_in_model"
        for e in expl
    )

    # Norris has grid=2 == quali_pos=2, so his penalty nudge IS applied
    nor_nudge = out.loc[out["driver_id"] == "norris", "news_nudge_log_odds"].iloc[0]
    assert nor_nudge < 0.0


def test_future_articles_are_filtered_out() -> None:
    as_of = datetime(2026, 12, 5, 18, 0, tzinfo=timezone.utc)
    articles = [
        {
            "title": "Pre-race Saturday article",
            "summary": "Published before cutoff.",
            "url": "https://example.com/before",
            "source": "BBC Sport F1",
            "published_at": "2026-12-05T12:00:00+00:00",
        },
        {
            "title": "Post-race Sunday winner article",
            "summary": "Published AFTER prediction time - must be excluded!",
            "url": "https://example.com/after",
            "source": "BBC Sport F1",
            "published_at": "2026-12-06T16:00:00+00:00",
        },
        {
            "title": "Pre-race Saturday article",  # duplicate title
            "summary": "Duplicate from another URL",
            "url": "https://example.com/before-dup",
            "source": "Motorsport.com F1",
            "published_at": "2026-12-05T12:05:00+00:00",
        },
    ]
    filtered = filter_and_deduplicate_articles(articles, as_of_time=as_of, lookback_days=3)
    assert len(filtered) == 1
    assert filtered[0]["url"] == "https://example.com/before"

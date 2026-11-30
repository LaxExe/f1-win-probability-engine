"""Public `predict(race, date, use_news=True)` interface and CLI.

Usage:
    python -m src.predict --race "Qatar Grand Prix" --date 2026-11-28 --no-news
    python -m src.predict --race "Abu Dhabi Grand Prix" --date 2026-12-05

Rules enforced:
- Uses ONLY historical data dated strictly before the race date.
- For past races (backtest), the news layer is off by default because no leak-free
  historical news archive exists.
- For upcoming/live races, fetches Saturday qualifying from Jolpica-F1 and fails loudly
  with a clear message if qualifying has not taken place yet.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.build_table import parse_qualifying_pages, parse_schedule
from src.collect_jolpica import JolpicaClient
from src.collect_news import fetch_recent_news
from src.collect_weather import WeatherClient
from src.config import FEATURES_PATH, NEWS_MAX_ABS_NUDGE, RACE_DRIVER_PATH
from src.features import build_features_for_race
from src.models import EnsembleWinModel
from src.news_signals import apply_news_adjustments, extract_signals, log_prediction


class QualifyingNotAvailableError(RuntimeError):
    """Raised when Saturday qualifying results are not yet published for a requested race."""


def _match_race_name(series: pd.Series, query: str) -> pd.Series:
    q = query.strip().lower()
    exact = series.str.lower() == q
    if exact.any():
        return exact
    return series.str.lower().str.contains(q, regex=False, na=False)


def _load_historical_features() -> pd.DataFrame:
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature table not found at {FEATURES_PATH}. Run `python -m src.features` first."
        )
    df = pd.read_parquet(FEATURES_PATH)
    df["race_date"] = pd.to_datetime(df["race_date"])
    return df


def predict(
    race: str,
    date: str,
    use_news: bool = True,
    return_details: bool = False,
    log_to_csv: bool = False,
    allow_projected_grid: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Predict Saturday-evening win probabilities for every driver on the grid.

    Args:
        race: Grand Prix name (e.g., "Abu Dhabi Grand Prix" or "British Grand Prix").
        date: Prediction date in YYYY-MM-DD format (typically Saturday before the race).
        use_news: Whether to apply the capped RSS news adjustment layer (live races only).
        return_details: If True, returns `(result_df, metadata_dict)` including news explanations.
        log_to_csv: If True, appends the prediction to `data/predictions_log.csv`.

    Returns:
        DataFrame with columns:
        `driver`, `constructor`, `grid`, `model_probability`, `news_adjustment`, `win_probability`,
        sorted descending by `win_probability` (sums to 1.0).
    """
    pred_date = pd.to_datetime(date).normalize()
    season = int(pred_date.year)
    features_df = _load_historical_features()

    # Check if this race is already in our historical completed table (backtest mode)
    season_races = features_df[features_df["season"] == season]
    matched_hist = season_races[_match_race_name(season_races["race_name"], race)].copy()

    is_backtest = False
    if not matched_hist.empty:
        target_race_date = matched_hist["race_date"].iloc[0]
        # Verify prediction date is within a sensible window around the race
        if abs((target_race_date - pred_date).days) <= 10:
            is_backtest = True

    metadata: dict[str, Any] = {
        "race": race,
        "prediction_date": date,
        "mode": "backtest" if is_backtest else "live",
        "news_applied": False,
        "news_explanations": [],
        "notice": None,
    }

    if is_backtest:
        race_df = matched_hist.copy()
        target_race_date = pd.to_datetime(race_df["race_date"].iloc[0])
        train_df = features_df[features_df["race_date"] < target_race_date].copy()
        if train_df.empty:
            raise ValueError(f"No historical training races exist before {target_race_date.date()}.")

        model = EnsembleWinModel().fit(train_df)
        race_df["model_probability"] = model.predict_proba(race_df)
        race_df["win_probability"] = race_df["model_probability"]
        race_df["news_adjustment"] = 0.0

        # Spec 4.7: For past-race backtests, news layer is off by default (no leak-free archive)
        if use_news:
            metadata["notice"] = (
                "Backtest mode: RSS news layer is automatically disabled for historical races "
                "because no leak-free historical news archive exists."
            )
    else:
        # Live / upcoming race mode
        schedule = parse_schedule(start_season=season, end_season=season)
        if schedule.empty:
            client = JolpicaClient()
            client.fetch_season_schedule(season, force_refresh=True)
            schedule = parse_schedule(start_season=season, end_season=season)

        sched_match = schedule[_match_race_name(schedule["race_name"], race)]
        if sched_match.empty:
            raise ValueError(
                f"Could not find race matching '{race}' in the {season} F1 schedule."
            )
        race_meta = sched_match.iloc[0]
        round_num = int(race_meta["round"])
        target_race_date = pd.to_datetime(race_meta["race_date"])

        # Fetch Saturday qualifying from Jolpica-F1
        client = JolpicaClient()
        q_pages = client.fetch_round_qualifying(season, round_num, force_refresh=True)
        q_df = parse_qualifying_pages(q_pages)
        raw_hist = pd.read_parquet(RACE_DRIVER_PATH)
        raw_hist["race_date"] = pd.to_datetime(raw_hist["race_date"])

        if q_df.empty:
            if not allow_projected_grid:
                raise QualifyingNotAvailableError(
                    f"Qualifying data for {season} Round {round_num} ({race_meta['race_name']}, "
                    f"race date {target_race_date.date()}) is not available yet on Jolpica-F1. "
                    "Run predict() on Saturday evening after qualifying finishes, or pass "
                    "--projected-grid for a pre-qualifying forecast using today's form."
                )
            # Project grid from the latest completed round's lineup + 5-race average qualifying pace
            season_hist = raw_hist[raw_hist["season"] == season]
            latest_rnd = int(season_hist["round"].max())
            q_df = season_hist[season_hist["round"] == latest_rnd][
                ["driver_id", "driver_code", "driver_name", "constructor_id", "constructor_name"]
            ].drop_duplicates(subset=["driver_id"]).copy()
            avg_q = season_hist.groupby("driver_id")["quali_pos"].apply(lambda s: float(s.tail(5).mean())).to_dict()
            q_df["proj_score"] = q_df["driver_id"].map(lambda d: avg_q.get(d, 15.0))
            q_df = q_df.sort_values("proj_score").reset_index(drop=True)
            q_df["season"] = season
            q_df["round"] = round_num
            q_df["quali_pos"] = np.arange(1, len(q_df) + 1, dtype=float)
            q_df["gap_to_pole"] = np.round((q_df["quali_pos"] - 1.0) * 0.11, 3)
            q_df["gap_to_pole_pct"] = np.round((q_df["gap_to_pole"] / 83.5) * 100.0, 3)
            metadata["mode"] = "live_projected_grid"
            metadata["notice"] = (
                "Pre-qualifying forecast: using projected grid from recent 5-race qualifying form "
                "+ today's Elo, Open-Meteo forecast, and live RSS news."
            )

        # Build pre-race grid table from qualifying (or projected grid)
        q_df["race_name"] = race_meta["race_name"]
        q_df["race_date"] = target_race_date
        q_df["circuit_id"] = race_meta["circuit_id"]
        q_df["circuit_name"] = race_meta["circuit_name"]
        q_df["circuit_lat"] = race_meta["circuit_lat"]
        q_df["circuit_lng"] = race_meta["circuit_lng"]
        q_df["grid"] = q_df["quali_pos"].astype(float)
        q_df["grid_is_pitlane"] = 0.0

        # Fetch live Open-Meteo race-day forecast
        w_client = WeatherClient()
        weather_row = w_client.fetch_race_weekend_weather(
            season=season,
            round_num=round_num,
            race_date=target_race_date,
            lat=race_meta["circuit_lat"],
            lng=race_meta["circuit_lng"],
        )
        for k in ("pre_race_temp_c", "pre_race_humidity_pct", "pre_race_wind_kph", "pre_race_rain_flag"):
            q_df[k] = weather_row.get(k, np.nan)

        # Build leak-free features strictly from races dated before target_race_date
        race_df = build_features_for_race(q_df, raw_hist)

        train_df = features_df[features_df["race_date"] < target_race_date].copy()
        model = EnsembleWinModel().fit(train_df)
        race_df["model_probability"] = model.predict_proba(race_df)
        race_df["win_probability"] = race_df["model_probability"]
        race_df["news_adjustment"] = 0.0

        if use_news:
            as_of = datetime(pred_date.year, pred_date.month, pred_date.day, 23, 59, tzinfo=timezone.utc)
            articles = fetch_recent_news(as_of_time=as_of)
            if articles:
                signals = extract_signals(articles, race_df)
                race_df, explanations = apply_news_adjustments(
                    race_df, signals, max_abs_nudge=NEWS_MAX_ABS_NUDGE
                )
                metadata["news_applied"] = True
                metadata["news_explanations"] = explanations
            else:
                metadata["notice"] = "No recent RSS articles available; using pure-model probabilities."

    if log_to_csv:
        log_prediction(race_df, prediction_date=date, use_news=metadata["news_applied"])

    result = (
        race_df[
            [
                "driver_name",
                "constructor_name",
                "grid",
                "model_probability",
                "news_adjustment",
                "win_probability",
            ]
        ]
        .rename(columns={"driver_name": "driver", "constructor_name": "constructor"})
        .sort_values("win_probability", ascending=False)
        .reset_index(drop=True)
    )

    if return_details:
        return result, metadata
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict Saturday-evening F1 win probabilities for a Grand Prix."
    )
    parser.add_argument("--race", required=True, help='Grand Prix name, e.g. "Abu Dhabi Grand Prix"')
    parser.add_argument("--date", required=True, help="Prediction date YYYY-MM-DD (Saturday before race)")
    parser.add_argument("--no-news", action="store_true", help="Disable the post-model RSS news layer")
    parser.add_argument("--log", action="store_true", help="Log prediction to data/predictions_log.csv")
    parser.add_argument(
        "--projected-grid",
        action="store_true",
        help="Allow pre-qualifying forecast for an upcoming race using recent 5-race qualifying form",
    )
    args = parser.parse_args()

    result, meta = predict(
        race=args.race,
        date=args.date,
        use_news=not args.no_news,
        return_details=True,
        log_to_csv=args.log,
        allow_projected_grid=args.projected_grid,
    )

    print(f"\n=== F1 Win Probabilities: {args.race} (as of {args.date}, mode={meta['mode']}) ===")
    if meta.get("notice"):
        print(f"Notice: {meta['notice']}")

    display = result.copy()
    display["grid"] = display["grid"].astype(int)
    display["model_pct"] = (display["model_probability"] * 100).map(lambda x: f"{x:5.2f}%")
    display["news_adj"] = (display["news_adjustment"] * 100).map(lambda x: f"{x:+5.2f}%")
    display["win_pct"] = (display["win_probability"] * 100).map(lambda x: f"{x:5.2f}%")
    print(
        display[["driver", "constructor", "grid", "model_pct", "news_adj", "win_pct"]].to_string(
            index=False
        )
    )
    print(f"\nProbability sum: {result['win_probability'].sum():.6f}")

    if meta.get("news_explanations"):
        print("\n--- News Signal Attribution ---")
        for ex in meta["news_explanations"][:10]:
            status = f"SKIPPED ({ex['skipped_reason']})" if ex.get("skipped_reason") else f"nudge={ex.get('applied_raw_nudge', 0):+.4f}"
            print(f"  [{ex['source']}] {ex['driver_or_team']} | {ex['signal_type']} | {status} | {ex['title']}")


if __name__ == "__main__":
    main()

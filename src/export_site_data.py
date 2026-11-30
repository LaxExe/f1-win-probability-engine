"""Export real walk-forward metrics, showcase races, and live 2026 upcoming-race predictor data for `docs/index.html`."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.build_table import parse_schedule
from src.collect_news import fetch_recent_news
from src.collect_weather import WeatherClient
from src.config import FEATURES_PATH, PROJECT_ROOT, RACE_DRIVER_PATH
from src.evaluate import run_model_comparison, walk_forward_evaluate
from src.features import build_features_for_race
from src.models import (
    EnsembleWinModel,
    GridBaselineModel,
    LINEAR_FEATURE_COLS,
    LogisticWinModel,
)
from src.news_signals import extract_signals

SITE_DATA_PATH = PROJECT_ROOT / "docs" / "data" / "site_data.json"

SHOWCASE_RACES = [
    (2026, "Qatar Grand Prix"),
    (2026, "Las Vegas Grand Prix"),
    (2026, "Brazilian Grand Prix"),
    (2026, "British Grand Prix"),
    (2026, "Monaco Grand Prix"),
    (2025, "Abu Dhabi Grand Prix"),
    (2025, "Monaco Grand Prix"),
    (2025, "British Grand Prix"),
    (2024, "British Grand Prix"),
    (2024, "São Paulo Grand Prix"),
    (2024, "Monaco Grand Prix"),
    (2023, "Singapore Grand Prix"),
]


def _build_upcoming_race_payload(features_df: pd.DataFrame) -> dict[str, Any]:
    """Build today's live 2026 upcoming race snapshot + real trained model parameters for in-browser inference."""
    raw_df = pd.read_parquet(RACE_DRIVER_PATH)
    raw_df["race_date"] = pd.to_datetime(raw_df["race_date"])

    # Fit LogisticWinModel on all 274 completed races through today
    lin_cols = [c for c in LINEAR_FEATURE_COLS if c in features_df.columns]
    live_model = LogisticWinModel(feature_cols=lin_cols).fit(features_df)
    pipe = live_model.pipeline_
    assert pipe is not None

    imputer = pipe.named_steps["imputer"]
    scaler = pipe.named_steps["scaler"]
    clf = pipe.named_steps["clf"]

    model_params = {
        "feature_cols": lin_cols,
        "medians": [round(float(x), 6) for x in imputer.statistics_],
        "means": [round(float(x), 6) for x in scaler.mean_],
        "scales": [round(float(x), 6) for x in scaler.scale_],
        "weights": [round(float(x), 6) for x in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
    }

    # Find next upcoming race on the 2026 schedule (Abu Dhabi GP, Round 23)
    sched = parse_schedule(2026, 2026)
    latest_completed = raw_df["race_date"].max()
    upcoming = sched[sched["race_date"] > latest_completed]
    if upcoming.empty:
        next_race = sched.iloc[-1]
    else:
        next_race = upcoming.iloc[0]

    season = int(next_race["season"])
    round_num = int(next_race["round"])
    race_date = pd.to_datetime(next_race["race_date"])

    # Use the active 2026 lineup from the latest completed race (Round 22 Qatar GP)
    latest_round = int(raw_df[raw_df["season"] == season]["round"].max())
    lineup = raw_df[(raw_df["season"] == season) & (raw_df["round"] == latest_round)][
        ["driver_id", "driver_code", "driver_name", "constructor_id", "constructor_name"]
    ].drop_duplicates(subset=["driver_id"]).copy()

    # Project an initial pre-qualifying grid from each driver's recent 5-race average qualifying position
    recent_2026 = raw_df[raw_df["season"] == season].sort_values("round")
    avg_q = (
        recent_2026.groupby("driver_id")["quali_pos"]
        .apply(lambda s: float(s.tail(5).mean()))
        .to_dict()
    )
    lineup["proj_q_score"] = lineup["driver_id"].map(lambda d: avg_q.get(d, 15.0))
    lineup = lineup.sort_values("proj_q_score").reset_index(drop=True)
    lineup["quali_pos"] = np.arange(1, len(lineup) + 1, dtype=float)
    lineup["grid"] = lineup["quali_pos"].copy()
    lineup["grid_is_pitlane"] = 0.0
    # Typical F1 qualifying gap progression (~0.11s per grid slot)
    lineup["gap_to_pole"] = np.round((lineup["quali_pos"] - 1.0) * 0.11, 3)
    lineup["gap_to_pole_pct"] = np.round((lineup["gap_to_pole"] / 83.5) * 100.0, 3)

    lineup["season"] = season
    lineup["round"] = round_num
    lineup["race_name"] = str(next_race["race_name"])
    lineup["race_date"] = race_date
    lineup["circuit_id"] = str(next_race["circuit_id"])
    lineup["circuit_name"] = str(next_race["circuit_name"])
    lineup["circuit_lat"] = float(next_race["circuit_lat"])
    lineup["circuit_lng"] = float(next_race["circuit_lng"])

    # Fetch live Open-Meteo forecast for race day
    w_client = WeatherClient()
    w_row = w_client.fetch_race_weekend_weather(
        season=season,
        round_num=round_num,
        race_date=race_date,
        lat=float(next_race["circuit_lat"]),
        lng=float(next_race["circuit_lng"]),
    )
    for k in ("pre_race_temp_c", "pre_race_humidity_pct", "pre_race_wind_kph", "pre_race_rain_flag"):
        lineup[k] = w_row.get(k, np.nan)

    # Build exact leak-free features strictly from races before Dec 6, 2026
    upcoming_feats = build_features_for_race(lineup, raw_df)
    upcoming_feats["initial_prob"] = live_model.predict_proba(upcoming_feats)

    # Fetch today's live RSS news signals (cached)
    now_utc = datetime.now(timezone.utc)
    articles = fetch_recent_news(as_of_time=now_utc)
    signals = extract_signals(articles, upcoming_feats)
    live_news_items = [
        {
            "driver_or_team": s.driver_or_team,
            "entity_type": s.entity_type,
            "signal_type": s.signal_type,
            "direction": s.direction,
            "raw_nudge": round(s.raw_nudge(), 4),
            "source": s.source,
            "published_at": s.published_at[:16],
            "title": s.title,
            "url": s.article_url,
        }
        for s in signals[:12]
    ]

    drivers_payload = []
    for row in upcoming_feats.itertuples(index=False):
        feat_dict = {}
        for col in lin_cols:
            val = getattr(row, col, np.nan)
            feat_dict[col] = None if pd.isna(val) else round(float(val), 5)
        drivers_payload.append(
            {
                "driver_id": str(row.driver_id),
                "driver": str(row.driver_name),
                "code": str(row.driver_code or "")[:3],
                "constructor_id": str(row.constructor_id),
                "constructor": str(row.constructor_name),
                "projected_grid": int(round(row.grid)),
                "gap_to_pole": round(float(row.gap_to_pole), 3),
                "driver_elo": round(float(row.driver_elo_pre), 0),
                "constructor_elo": round(float(row.constructor_elo_pre), 0),
                "season_points": round(float(row.driver_season_points_pre), 1),
                "championship_pos": int(round(row.driver_championship_pos_pre)),
                "initial_prob": round(float(row.initial_prob), 5),
                "features": feat_dict,
            }
        )

    return {
        "as_of_date": now_utc.strftime("%Y-%m-%d"),
        "season": season,
        "round": round_num,
        "race_name": str(next_race["race_name"]),
        "circuit_name": str(next_race["circuit_name"]),
        "race_date": race_date.strftime("%Y-%m-%d"),
        "forecast": {
            "temp_c": None if pd.isna(w_row.get("pre_race_temp_c")) else round(float(w_row["pre_race_temp_c"]), 1),
            "humidity_pct": None if pd.isna(w_row.get("pre_race_humidity_pct")) else round(float(w_row["pre_race_humidity_pct"]), 0),
            "wind_kph": None if pd.isna(w_row.get("pre_race_wind_kph")) else round(float(w_row["pre_race_wind_kph"]), 1),
            "rain_prob_pct": None if pd.isna(w_row.get("forecast_rain_prob_pct")) else round(float(w_row["forecast_rain_prob_pct"]), 0),
            "rain_flag": int(w_row.get("pre_race_rain_flag", 0) or 0),
            "source": str(w_row.get("weather_source", "open_meteo_live_forecast")),
        },
        "live_news_count": len(articles),
        "live_signals": live_news_items,
        "model_params": model_params,
        "drivers": drivers_payload,
    }


def export_site_data(output_path: Path = SITE_DATA_PATH) -> dict[str, Any]:
    df = pd.read_parquet(FEATURES_PATH)
    test_seasons = list(range(2019, 2027))

    comp_df, _ = run_model_comparison(df, test_seasons=test_seasons)
    base_pred, base_season, _ = walk_forward_evaluate(
        df, lambda: GridBaselineModel(), test_seasons=test_seasons
    )
    ens_pred, ens_season, _ = walk_forward_evaluate(
        df, lambda: EnsembleWinModel(), test_seasons=test_seasons
    )

    merged = ens_pred.merge(
        base_pred[["season", "round", "driver_id", "win_probability"]],
        on=["season", "round", "driver_id"],
        suffixes=("_ens", "_base"),
    )

    races_payload: list[dict[str, Any]] = []
    for season, race_name in SHOWCASE_RACES:
        sub = merged[
            (merged["season"] == season)
            & (merged["race_name"].str.lower() == race_name.lower())
        ].sort_values("win_probability_ens", ascending=False)
        if sub.empty:
            continue

        first = sub.iloc[0]
        winner_row = sub[sub["won"] == 1].iloc[0] if (sub["won"] == 1).any() else None
        drivers = []
        for row in sub.head(12).itertuples(index=False):
            drivers.append(
                {
                    "driver_id": str(row.driver_id),
                    "driver": str(row.driver_name),
                    "code": str(row.driver_code or "")[:3],
                    "constructor": str(row.constructor_name),
                    "grid": int(round(row.grid)),
                    "quali_pos": int(round(row.quali_pos)) if pd.notna(row.quali_pos) else int(round(row.grid)),
                    "gap_to_pole": round(float(row.gap_to_pole), 3) if pd.notna(row.gap_to_pole) else None,
                    "driver_elo": round(float(row.driver_elo_pre), 0),
                    "ensemble_prob": round(float(row.win_probability_ens), 5),
                    "baseline_prob": round(float(row.win_probability_base), 5),
                    "finish_pos": int(row.finish_pos) if pd.notna(row.finish_pos) else None,
                    "won": int(row.won),
                }
            )

        races_payload.append(
            {
                "id": f"{season}-{int(first['round'])}",
                "season": int(season),
                "round": int(first["round"]),
                "race_name": str(first["race_name"]),
                "circuit_name": str(first["circuit_name"]),
                "race_date": pd.to_datetime(first["race_date"]).strftime("%Y-%m-%d"),
                "pre_race_temp_c": round(float(first["pre_race_temp_c"]), 1) if pd.notna(first.get("pre_race_temp_c")) else None,
                "pre_race_rain_flag": int(first.get("pre_race_rain_flag", 0) or 0),
                "winner": str(winner_row["driver_name"]) if winner_row is not None else None,
                "winner_grid": int(round(winner_row["grid"])) if winner_row is not None else None,
                "drivers": drivers,
            }
        )

    season_merge = base_season[["season", "n_races", "winner_log_loss", "top1_accuracy"]].merge(
        ens_season[["season", "winner_log_loss", "brier_score", "top1_accuracy", "top3_accuracy"]],
        on="season",
        suffixes=("_base", "_ens"),
    )
    seasons_payload = [
        {
            "season": int(r.season),
            "n_races": int(r.n_races),
            "baseline_ll": round(float(r.winner_log_loss_base), 4),
            "ensemble_ll": round(float(r.winner_log_loss_ens), 4),
            "ll_gain": round(float(r.winner_log_loss_base - r.winner_log_loss_ens), 4),
            "brier": round(float(r.brier_score), 4),
            "baseline_top1": round(float(r.top1_accuracy_base), 4),
            "ensemble_top1": round(float(r.top1_accuracy_ens), 4),
            "ensemble_top3": round(float(r.top3_accuracy), 4),
        }
        for r in season_merge.itertuples(index=False)
    ]

    models_payload = [
        {
            "model": str(r.model),
            "n_races": int(r.n_races),
            "winner_log_loss": round(float(r.winner_log_loss), 4),
            "brier_score": round(float(r.brier_score), 4),
            "top1_accuracy": round(float(r.top1_accuracy), 4),
            "top3_accuracy": round(float(r.top3_accuracy), 4),
            "ece": round(float(r.ece), 4),
        }
        for r in comp_df.itertuples(index=False)
    ]

    upcoming_payload = _build_upcoming_race_payload(df)

    payload = {
        "meta": {
            "total_races_dataset": int(df[["season", "round"]].drop_duplicates().shape[0]),
            "total_rows_dataset": int(len(df)),
            "held_out_races": int(ens_season["n_races"].sum()),
            "seasons_covered": "2014–2026",
            "held_out_window": "2019–2026",
            "version": "v1.0.0",
        },
        "models": models_payload,
        "seasons": seasons_payload,
        "races": races_payload,
        "upcoming": upcoming_payload,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(
        f"[site] Exported {len(races_payload)} showcase races + upcoming "
        f"{upcoming_payload['season']} {upcoming_payload['race_name']} "
        f"({len(upcoming_payload['drivers'])} drivers, {len(upcoming_payload['live_signals'])} live RSS signals) -> {output_path}"
    )
    return payload


if __name__ == "__main__":
    export_site_data()

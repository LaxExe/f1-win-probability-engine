"""Export real walk-forward evaluation metrics and sample race predictions for `docs/index.html`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FEATURES_PATH, PROJECT_ROOT
from src.evaluate import run_model_comparison, walk_forward_evaluate
from src.models import EnsembleWinModel, GridBaselineModel

SITE_DATA_PATH = PROJECT_ROOT / "docs" / "data" / "site_data.json"

# Showcase races across 2023-2026 (strictly out-of-sample walk-forward predictions)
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


def export_site_data(output_path: Path = SITE_DATA_PATH) -> dict[str, Any]:
    df = pd.read_parquet(FEATURES_PATH)
    test_seasons = list(range(2019, 2027))

    # Run full walk-forward comparison
    comp_df, preds_map = run_model_comparison(df, test_seasons=test_seasons)
    base_pred, base_season, _ = walk_forward_evaluate(
        df, lambda: GridBaselineModel(), test_seasons=test_seasons
    )
    ens_pred, ens_season, _ = walk_forward_evaluate(
        df, lambda: EnsembleWinModel(), test_seasons=test_seasons
    )

    # Merge baseline and ensemble predictions per row for showcase races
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

    # Season breakdown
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
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"[site] Exported {len(races_payload)} showcase races & metrics -> {output_path}")
    return payload


if __name__ == "__main__":
    export_site_data()

"""Build the cleaned `race_driver` table from cached Jolpica-F1 JSON files.

Each row represents one (season, round, driver_id) entry in a completed Grand Prix.
Outcome columns (`finish_pos`, `status`, `points`, `won`) are strictly label-side and
must never be used as features for that same race.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    END_SEASON,
    JOLPICA_CACHE_DIR,
    PROCESSED_DIR,
    RACE_DRIVER_PATH,
    START_SEASON,
)

LAP_TIME_RE = re.compile(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$")


def parse_lap_time_seconds(time_str: str | None) -> float:
    """Convert an Ergast/Jolpica lap time string like '1:29.708' into float seconds."""
    if not time_str or not isinstance(time_str, str):
        return np.nan
    cleaned = time_str.strip()
    match = LAP_TIME_RE.match(cleaned)
    if not match:
        return np.nan
    minutes = int(match.group(1)) if match.group(1) else 0
    seconds = float(match.group(2))
    return minutes * 60.0 + seconds


def _load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def parse_circuits(cache_dir: Path = JOLPICA_CACHE_DIR) -> pd.DataFrame:
    """Parse cached circuit metadata (lat/lng, country, locality)."""
    pages = _load_json(cache_dir / "circuits.json")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in pages:
        for c in page.get("MRData", {}).get("CircuitTable", {}).get("Circuits", []):
            cid = c["circuitId"]
            if cid in seen:
                continue
            seen.add(cid)
            loc = c.get("Location", {})
            rows.append(
                {
                    "circuit_id": cid,
                    "circuit_name": c.get("circuitName"),
                    "circuit_country": loc.get("country"),
                    "circuit_locality": loc.get("locality"),
                    "circuit_lat": float(loc["lat"]) if loc.get("lat") else np.nan,
                    "circuit_lng": float(loc["long"]) if loc.get("long") else np.nan,
                }
            )
    return pd.DataFrame(rows)


def parse_schedule(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    cache_dir: Path = JOLPICA_CACHE_DIR,
) -> pd.DataFrame:
    """Parse cached race schedules across seasons."""
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for season in range(start_season, end_season + 1):
        pages = _load_json(cache_dir / f"schedule_{season}.json")
        for page in pages:
            for race in page.get("MRData", {}).get("RaceTable", {}).get("Races", []):
                key = (int(race["season"]), int(race["round"]))
                if key in seen:
                    continue
                seen.add(key)
                circuit = race.get("Circuit", {})
                loc = circuit.get("Location", {})
                rows.append(
                    {
                        "season": key[0],
                        "round": key[1],
                        "race_name": race.get("raceName"),
                        "race_date": pd.to_datetime(race.get("date")),
                        "race_time_utc": race.get("time"),
                        "circuit_id": circuit.get("circuitId"),
                        "circuit_name": circuit.get("circuitName"),
                        "circuit_lat": float(loc["lat"]) if loc.get("lat") else np.nan,
                        "circuit_lng": float(loc["long"]) if loc.get("long") else np.nan,
                    }
                )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["season", "round"]).reset_index(drop=True)
    return df


def parse_qualifying_pages(pages: list[dict[str, Any]]) -> pd.DataFrame:
    """Parse paginated qualifying JSON into one row per (season, round, driver_id)."""
    rows: list[dict[str, Any]] = []
    for page in pages:
        for race in page.get("MRData", {}).get("RaceTable", {}).get("Races", []):
            season = int(race["season"])
            rnd = int(race["round"])
            for q in race.get("QualifyingResults", []):
                driver = q["Driver"]
                constructor = q["Constructor"]
                q1 = parse_lap_time_seconds(q.get("Q1"))
                q2 = parse_lap_time_seconds(q.get("Q2"))
                q3 = parse_lap_time_seconds(q.get("Q3"))
                times = [t for t in (q1, q2, q3) if pd.notna(t)]
                q_best = min(times) if times else np.nan
                rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "driver_id": driver["driverId"],
                        "driver_code": driver.get("code"),
                        "driver_name": f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip(),
                        "constructor_id": constructor["constructorId"],
                        "constructor_name": constructor.get("name"),
                        "quali_pos": int(q["position"]) if q.get("position") else np.nan,
                        "q1_sec": q1,
                        "q2_sec": q2,
                        "q3_sec": q3,
                        "q_best_time": q_best,
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Deduplicate in case a boundary record appeared across pages
    df = df.drop_duplicates(subset=["season", "round", "driver_id"], keep="first")

    # Compute pole time and gap to pole within each race
    pole_times = df.groupby(["season", "round"])["q_best_time"].transform("min")
    df["pole_time"] = pole_times
    df["gap_to_pole"] = df["q_best_time"] - df["pole_time"]
    df["gap_to_pole_pct"] = (df["gap_to_pole"] / df["pole_time"]) * 100.0
    return df


def parse_results_pages(pages: list[dict[str, Any]]) -> pd.DataFrame:
    """Parse paginated race results JSON into one row per (season, round, driver_id)."""
    rows: list[dict[str, Any]] = []
    for page in pages:
        for race in page.get("MRData", {}).get("RaceTable", {}).get("Races", []):
            season = int(race["season"])
            rnd = int(race["round"])
            circuit = race.get("Circuit", {})
            loc = circuit.get("Location", {})
            for r in race.get("Results", []):
                driver = r["Driver"]
                constructor = r["Constructor"]
                raw_grid = int(r["grid"]) if r.get("grid") is not None else np.nan
                finish_pos = int(r["position"]) if r.get("position") else np.nan
                rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "race_name": race.get("raceName"),
                        "race_date": pd.to_datetime(race.get("date")),
                        "circuit_id": circuit.get("circuitId"),
                        "circuit_name": circuit.get("circuitName"),
                        "circuit_lat": float(loc["lat"]) if loc.get("lat") else np.nan,
                        "circuit_lng": float(loc["long"]) if loc.get("long") else np.nan,
                        "driver_id": driver["driverId"],
                        "driver_code": driver.get("code"),
                        "driver_name": f"{driver.get('givenName', '')} {driver.get('familyName', '')}".strip(),
                        "constructor_id": constructor["constructorId"],
                        "constructor_name": constructor.get("name"),
                        "grid_raw": raw_grid,
                        "finish_pos": finish_pos,
                        "position_text": r.get("positionText"),
                        "status": r.get("status"),
                        "points": float(r.get("points", 0.0)),
                        "laps_completed": int(r.get("laps", 0)),
                        "won": 1 if finish_pos == 1 else 0,
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.drop_duplicates(subset=["season", "round", "driver_id"], keep="first")
    return df


def build_race_driver_table(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    cache_dir: Path = JOLPICA_CACHE_DIR,
    save_path: Path | None = RACE_DRIVER_PATH,
) -> pd.DataFrame:
    """Merge Jolpica race results and qualifying into the core `race_driver` table."""
    result_frames: list[pd.DataFrame] = []
    quali_frames: list[pd.DataFrame] = []

    for season in range(start_season, end_season + 1):
        res_pages = _load_json(cache_dir / f"results_{season}.json")
        if res_pages:
            res_df = parse_results_pages(res_pages)
            if not res_df.empty:
                result_frames.append(res_df)

        q_pages = _load_json(cache_dir / f"qualifying_{season}.json")
        if q_pages:
            q_df = parse_qualifying_pages(q_pages)
            if not q_df.empty:
                quali_frames.append(q_df)

    if not result_frames:
        raise FileNotFoundError(
            f"No cached race results found in {cache_dir}. Run `python -m src.collect_jolpica` first."
        )

    results_all = pd.concat(result_frames, ignore_index=True)
    quali_all = (
        pd.concat(quali_frames, ignore_index=True)
        if quali_frames
        else pd.DataFrame(
            columns=[
                "season",
                "round",
                "driver_id",
                "quali_pos",
                "q1_sec",
                "q2_sec",
                "q3_sec",
                "q_best_time",
                "pole_time",
                "gap_to_pole",
                "gap_to_pole_pct",
            ]
        )
    )

    quali_cols = [
        "season",
        "round",
        "driver_id",
        "quali_pos",
        "q1_sec",
        "q2_sec",
        "q3_sec",
        "q_best_time",
        "pole_time",
        "gap_to_pole",
        "gap_to_pole_pct",
    ]
    df = results_all.merge(
        quali_all[quali_cols],
        on=["season", "round", "driver_id"],
        how="left",
    )

    # Pit-lane starts are encoded as grid=0 in Ergast/Jolpica.
    # Treating 0 as "better than P1" would mislead any numeric model, so we map
    # pit-lane starts to (max_grid_in_race + 1) and preserve an explicit flag.
    df["grid_is_pitlane"] = (df["grid_raw"] == 0).astype(int)
    max_grid_per_race = df.groupby(["season", "round"])["grid_raw"].transform("max")

    df["grid"] = df["grid_raw"].astype(float)
    pitlane_mask = df["grid_raw"] == 0
    df.loc[pitlane_mask, "grid"] = max_grid_per_race[pitlane_mask] + 1.0

    # If grid is completely missing, fall back to qualifying position
    missing_grid = df["grid"].isna()
    df["grid_source"] = np.where(missing_grid, "quali_fallback", "official_grid")
    df.loc[missing_grid, "grid"] = df.loc[missing_grid, "quali_pos"]
    df["grid"] = df["grid"].astype(float)

    df = df.sort_values(["race_date", "season", "round", "finish_pos"]).reset_index(drop=True)

    if save_path is not None:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(save_path, index=False)
        print(
            f"[build_table] Saved {len(df):,} rows across "
            f"{df[['season', 'round']].drop_duplicates().shape[0]} races to {save_path}"
        )

    return df


if __name__ == "__main__":
    build_race_driver_table()

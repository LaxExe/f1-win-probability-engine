"""Practice pace collector (OpenF1 keyless primary + optional FastF1 authenticated backend).

Why OpenF1 as primary?
FastF1 3.10+ requires an authenticated F1 account login to pull F1 live-timing data.
OpenF1 (https://api.openf1.org/v1/) provides free, unauthenticated access to Free Practice
(FP1/FP2/FP3) lap times from 2023 onward. Every response is cached to disk under
`data/raw/fastf1/openf1/` so nothing is ever re-downloaded.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import FASTF1_CACHE_DIR, PROCESSED_DIR

OPENF1_BASE_URL = "https://api.openf1.org/v1"
PRACTICE_TABLE_PATH = PROCESSED_DIR / "practice_pace.parquet"


class OpenF1Client:
    """Throttled, caching HTTP client for OpenF1 practice lap data."""

    def __init__(self, cache_dir: Path | None = None, min_interval_sec: float = 0.35) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else (FASTF1_CACHE_DIR / "openf1")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self._last_ts = 0.0
        self.session = requests.Session()

    def _get(self, endpoint: str, params: dict[str, Any], cache_key: str) -> list[dict[str, Any]]:
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

        elapsed = time.monotonic() - self._last_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_ts = time.monotonic()

        url = f"{OPENF1_BASE_URL}/{endpoint.lstrip('/')}"
        for attempt in range(4):
            try:
                resp = self.session.get(url, params=params, timeout=25)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        with cache_path.open("w", encoding="utf-8") as fh:
                            json.dump(data, fh)
                        return data
                    return []
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                return []
            except requests.RequestException:
                time.sleep(1.5 * (2**attempt))
        return []

    def fetch_season_practice_pace(self, season: int, race_schedule: pd.DataFrame) -> pd.DataFrame:
        """Fetch best FP2/FP3 lap pace per driver for all meetings in a season."""
        sessions = self._get("sessions", {"year": season}, f"sessions_{season}")
        if not sessions:
            return pd.DataFrame()

        # Group practice sessions by meeting_key
        practice_sessions: dict[int, list[dict[str, Any]]] = {}
        race_dates_by_meeting: dict[int, pd.Timestamp] = {}
        for s in sessions:
            mk = s.get("meeting_key")
            sname = s.get("session_name", "")
            if sname == "Race" and s.get("date_start"):
                race_dates_by_meeting[mk] = pd.to_datetime(s["date_start"]).tz_localize(None).normalize()
            if sname in ("Practice 2", "Practice 3", "Practice 1"):
                practice_sessions.setdefault(mk, []).append(s)

        # Match each OpenF1 meeting to (season, round) by closest race_date within +-2 days
        sched = race_schedule[race_schedule["season"] == season].copy()
        sched["race_date_norm"] = pd.to_datetime(sched["race_date"]).dt.normalize()

        rows: list[dict[str, Any]] = []
        for mk, sess_list in practice_sessions.items():
            m_date = race_dates_by_meeting.get(mk)
            if m_date is None or sched.empty:
                continue
            diffs = (sched["race_date_norm"] - m_date).abs()
            best_idx = diffs.idxmin()
            if diffs.loc[best_idx] > pd.Timedelta(days=3):
                continue
            round_num = int(sched.loc[best_idx, "round"])

            # Prefer FP3 and FP2; fall back to FP1 on Sprint weekends
            preferred = [s for s in sess_list if s.get("session_name") in ("Practice 2", "Practice 3")]
            chosen = preferred if preferred else sess_list

            # Map driver_number -> 3-letter acronym
            drivers = self._get("drivers", {"session_key": chosen[0]["session_key"]}, f"drivers_{chosen[0]['session_key']}")
            num_to_code = {
                int(d["driver_number"]): str(d.get("name_acronym", "")).upper()
                for d in drivers
                if d.get("driver_number") is not None and d.get("name_acronym")
            }

            best_lap_by_code: dict[str, float] = {}
            for s in chosen:
                sk = s["session_key"]
                laps = self._get("laps", {"session_key": sk}, f"laps_{sk}")
                for lap in laps:
                    dur = lap.get("lap_duration")
                    dnum = lap.get("driver_number")
                    if dur is None or dnum is None or dur < 50.0 or dur > 180.0:
                        continue
                    code = num_to_code.get(int(dnum))
                    if not code:
                        continue
                    if code not in best_lap_by_code or float(dur) < best_lap_by_code[code]:
                        best_lap_by_code[code] = float(dur)

            if not best_lap_by_code:
                continue
            fastest = min(best_lap_by_code.values())
            for code, sec in best_lap_by_code.items():
                gap = sec - fastest
                rows.append(
                    {
                        "season": int(season),
                        "round": round_num,
                        "driver_code": code,
                        "practice_best_sec": sec,
                        "practice_gap_to_fastest": gap,
                        "practice_gap_pct": (gap / fastest) * 100.0,
                    }
                )

        return pd.DataFrame(rows)


def collect_practice_pace(
    seasons: list[int],
    race_driver_df: pd.DataFrame,
    save_path: Path = PRACTICE_TABLE_PATH,
) -> pd.DataFrame:
    """Collect and cache practice pace across the requested seasons via OpenF1."""
    client = OpenF1Client()
    sched = race_driver_df[["season", "round", "race_date"]].drop_duplicates(subset=["season", "round"])

    frames: list[pd.DataFrame] = []
    for season in seasons:
        print(f"[openf1] Collecting practice pace for season {season}...")
        sdf = client.fetch_season_practice_pace(season, sched)
        if not sdf.empty:
            frames.append(sdf)
            print(f"[openf1]   -> {len(sdf)} driver-session rows across {sdf['round'].nunique()} rounds")

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=[
            "season",
            "round",
            "driver_code",
            "practice_best_sec",
            "practice_gap_to_fastest",
            "practice_gap_pct",
        ]
    )

    if save_path.exists() and not out.empty:
        prev = pd.read_parquet(save_path)
        out = pd.concat([prev, out], ignore_index=True).drop_duplicates(
            subset=["season", "round", "driver_code"], keep="last"
        )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(save_path, index=False)
    print(f"[openf1] Saved {len(out):,} practice pace rows -> {save_path}")
    return out


if __name__ == "__main__":
    import argparse
    from src.config import RACE_DRIVER_PATH

    parser = argparse.ArgumentParser(description="Collect practice pace via OpenF1.")
    parser.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025])
    args = parser.parse_args()
    rd = pd.read_parquet(RACE_DRIVER_PATH)
    collect_practice_pace(args.seasons, rd)

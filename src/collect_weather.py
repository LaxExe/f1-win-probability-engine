"""Open-Meteo weather collector for historical backtests and live race-day forecasts.

Leakage discipline:
- For any historical race on Sunday `race_date`:
  * Pre-race weather features come from **Saturday (`race_date - 1 day`)** observed weather
    (temperature, humidity, precipitation, wind) via Open-Meteo Archive, plus Open-Meteo's
    Historical Forecast API (`precipitation_probability_max`) when available (2022+).
  * Race-day (`race_date`) observed precipitation is stored ONLY as `race_day_is_wet`
    so we can compute each driver's *historical* wet-weather over/under-performance from
    strictly *prior* wet races (`prior_race_date < current_race_date`). Never used as a
    same-race feature!
- For upcoming live races within 16 days:
  * Uses Open-Meteo's live Forecast API for `race_date` (available on Saturday evening).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.config import (
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    OPEN_METEO_HISTORICAL_FORECAST_URL,
    OPEN_METEO_TIMEOUT_SEC,
    PROCESSED_DIR,
    RACE_DRIVER_PATH,
    WEATHER_CACHE_DIR,
)

WEATHER_TABLE_PATH = PROCESSED_DIR / "race_weather.parquet"


class WeatherClient:
    """Caching HTTP client for Open-Meteo weather endpoints."""

    def __init__(self, cache_dir: Path = WEATHER_CACHE_DIR, min_interval_sec: float = 0.12) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self._last_ts = 0.0
        self.session = requests.Session()

    def _get(self, url: str, params: dict[str, Any], cache_key: str) -> dict[str, Any]:
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

        elapsed = time.monotonic() - self._last_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_ts = time.monotonic()

        for attempt in range(4):
            try:
                resp = self.session.get(url, params=params, timeout=OPEN_METEO_TIMEOUT_SEC)
                if resp.status_code == 200:
                    data = resp.json()
                    with cache_path.open("w", encoding="utf-8") as fh:
                        json.dump(data, fh)
                    return data
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                return {}
            except requests.RequestException:
                time.sleep(1.5 * (2**attempt))
        return {}

    def fetch_race_weekend_weather(
        self,
        season: int,
        round_num: int,
        race_date: pd.Timestamp,
        lat: float,
        lng: float,
    ) -> dict[str, Any]:
        """Fetch Saturday pre-race weather and Sunday wet-race indicator for a race."""
        sat_str = (race_date - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        sun_str = race_date.strftime("%Y-%m-%d")

        today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
        is_future = race_date >= today

        row: dict[str, Any] = {
            "season": int(season),
            "round": int(round_num),
            "pre_race_temp_c": np.nan,
            "pre_race_humidity_pct": np.nan,
            "pre_race_precip_mm": np.nan,
            "pre_race_wind_kph": np.nan,
            "forecast_rain_prob_pct": np.nan,
            "pre_race_rain_flag": 0.0,
            "race_day_is_wet": np.nan,
            "weather_source": "missing",
        }

        if pd.isna(lat) or pd.isna(lng):
            return row

        if is_future:
            data = self._get(
                OPEN_METEO_FORECAST_URL,
                params={
                    "latitude": round(float(lat), 4),
                    "longitude": round(float(lng), 4),
                    "start_date": sun_str,
                    "end_date": sun_str,
                    "daily": "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,precipitation_probability_max,wind_speed_10m_max",
                    "timezone": "UTC",
                },
                cache_key=f"forecast_{season}_r{round_num}_{sun_str}",
            )
            daily = data.get("daily", {})
            if daily and daily.get("time"):
                row["pre_race_temp_c"] = _first_float(daily.get("temperature_2m_mean"))
                row["pre_race_humidity_pct"] = _first_float(daily.get("relative_humidity_2m_mean"))
                row["pre_race_precip_mm"] = _first_float(daily.get("precipitation_sum"))
                row["pre_race_wind_kph"] = _first_float(daily.get("wind_speed_10m_max"))
                row["forecast_rain_prob_pct"] = _first_float(daily.get("precipitation_probability_max"))
                rain_prob = row["forecast_rain_prob_pct"]
                precip = row["pre_race_precip_mm"]
                row["pre_race_rain_flag"] = float(
                    (pd.notna(rain_prob) and rain_prob >= 40.0) or (pd.notna(precip) and precip >= 1.0)
                )
                row["weather_source"] = "open_meteo_live_forecast"
            return row

        # Historical race: fetch Saturday (pre-race) + Sunday (for historical wet-race tagging only)
        arch = self._get(
            OPEN_METEO_ARCHIVE_URL,
            params={
                "latitude": round(float(lat), 4),
                "longitude": round(float(lng), 4),
                "start_date": sat_str,
                "end_date": sun_str,
                "daily": "temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_max",
                "timezone": "UTC",
            },
            cache_key=f"archive_{season}_r{round_num}_{sun_str}",
        )
        daily = arch.get("daily", {})
        if daily and daily.get("time"):
            # Index 0 is Saturday (pre-race qualifying day); index 1 is Sunday (race day)
            row["pre_race_temp_c"] = _idx_float(daily.get("temperature_2m_mean"), 0)
            row["pre_race_humidity_pct"] = _idx_float(daily.get("relative_humidity_2m_mean"), 0)
            row["pre_race_precip_mm"] = _idx_float(daily.get("precipitation_sum"), 0)
            row["pre_race_wind_kph"] = _idx_float(daily.get("wind_speed_10m_max"), 0)
            sat_precip = row["pre_race_precip_mm"]
            row["pre_race_rain_flag"] = float(pd.notna(sat_precip) and sat_precip >= 1.0)

            sun_precip = _idx_float(daily.get("precipitation_sum"), 1)
            row["race_day_is_wet"] = float(pd.notna(sun_precip) and sun_precip >= 1.5)
            row["weather_source"] = "open_meteo_saturday_archive"

        # For 2022+ races, also pull Open-Meteo's Historical Forecast rain probability
        if season >= 2022:
            hf = self._get(
                OPEN_METEO_HISTORICAL_FORECAST_URL,
                params={
                    "latitude": round(float(lat), 4),
                    "longitude": round(float(lng), 4),
                    "start_date": sun_str,
                    "end_date": sun_str,
                    "daily": "precipitation_probability_max",
                    "timezone": "UTC",
                },
                cache_key=f"hist_forecast_{season}_r{round_num}_{sun_str}",
            )
            hf_daily = hf.get("daily", {})
            if hf_daily and hf_daily.get("time"):
                prob = _first_float(hf_daily.get("precipitation_probability_max"))
                if pd.notna(prob):
                    row["forecast_rain_prob_pct"] = prob
                    row["pre_race_rain_flag"] = float(prob >= 40.0 or row["pre_race_rain_flag"] == 1.0)
                    row["weather_source"] = "open_meteo_historical_forecast"

        return row


def _first_float(vals: list[Any] | None) -> float:
    if not vals or vals[0] is None:
        return np.nan
    return float(vals[0])


def _idx_float(vals: list[Any] | None, idx: int) -> float:
    if not vals or len(vals) <= idx or vals[idx] is None:
        return np.nan
    return float(vals[idx])


def collect_all_weather(
    race_driver_df: pd.DataFrame | None = None,
    save_path: Path = WEATHER_TABLE_PATH,
) -> pd.DataFrame:
    """Collect and cache weekend weather for every race in `race_driver`."""
    if race_driver_df is None:
        race_driver_df = pd.read_parquet(RACE_DRIVER_PATH)

    races = (
        race_driver_df[["season", "round", "race_date", "circuit_lat", "circuit_lng"]]
        .drop_duplicates(subset=["season", "round"])
        .sort_values(["season", "round"])
    )

    client = WeatherClient()
    rows: list[dict[str, Any]] = []
    total = len(races)
    for i, r in enumerate(races.itertuples(index=False), start=1):
        if i == 1 or i % 50 == 0 or i == total:
            print(f"[weather] Fetching race {i}/{total} ({r.season} R{r.round})...")
        rows.append(
            client.fetch_race_weekend_weather(
                season=int(r.season),
                round_num=int(r.round),
                race_date=pd.to_datetime(r.race_date),
                lat=r.circuit_lat,
                lng=r.circuit_lng,
            )
        )

    wdf = pd.DataFrame(rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    wdf.to_parquet(save_path, index=False)
    print(f"[weather] Saved weather for {len(wdf)} races -> {save_path}")
    return wdf


if __name__ == "__main__":
    collect_all_weather()

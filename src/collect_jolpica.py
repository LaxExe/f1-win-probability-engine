"""Jolpica-F1 API data collector with rate limiting, retries, pagination, and disk caching.

Jolpica-F1 (https://api.jolpi.ca/ergast/f1/) is the community-maintained successor to the
retired Ergast F1 API. We pull season-level endpoints (limit=100) rather than round-by-round
endpoints to stay comfortably within the hourly request budget, and we cache every raw JSON
page to disk so we never re-download data we already have.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from src.config import (
    END_SEASON,
    JOLPICA_BACKOFF_BASE_SEC,
    JOLPICA_BASE_URL,
    JOLPICA_CACHE_DIR,
    JOLPICA_MAX_RETRIES,
    JOLPICA_MIN_REQUEST_INTERVAL_SEC,
    JOLPICA_PAGE_LIMIT,
    JOLPICA_TIMEOUT_SEC,
    START_SEASON,
)


class JolpicaClient:
    """Throttled, caching HTTP client for the Jolpica-F1 API."""

    def __init__(
        self,
        cache_dir: Path = JOLPICA_CACHE_DIR,
        min_interval_sec: float = JOLPICA_MIN_REQUEST_INTERVAL_SEC,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval_sec = min_interval_sec
        self._last_request_ts = 0.0
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "f1-win-probability-engine/1.0 (research/educational)"}
        )

    def _throttle(self) -> None:
        """Sleep if needed so consecutive requests respect the rate limit."""
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)

    def _get_json(self, endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Perform a single GET request with exponential backoff on 429/5xx errors."""
        url = f"{JOLPICA_BASE_URL}/{endpoint.lstrip('/')}"
        for attempt in range(JOLPICA_MAX_RETRIES):
            self._throttle()
            self._last_request_ts = time.monotonic()
            try:
                resp = self.session.get(url, params=params, timeout=JOLPICA_TIMEOUT_SEC)
            except requests.RequestException as exc:
                wait = JOLPICA_BACKOFF_BASE_SEC * (2**attempt)
                if attempt == JOLPICA_MAX_RETRIES - 1:
                    raise RuntimeError(f"Jolpica request failed after retries: {url}") from exc
                print(f"[jolpica] Network error ({exc}); retrying in {wait:.1f}s...")
                time.sleep(wait)
                continue

            if resp.status_code == 200:
                return resp.json()

            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                wait = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit()
                    else JOLPICA_BACKOFF_BASE_SEC * (2**attempt)
                )
                if attempt == JOLPICA_MAX_RETRIES - 1:
                    raise RuntimeError(
                        f"Jolpica HTTP {resp.status_code} on {url} after {JOLPICA_MAX_RETRIES} retries"
                    )
                print(f"[jolpica] HTTP {resp.status_code} on {url}; backing off {wait:.1f}s...")
                time.sleep(wait)
                continue

            raise RuntimeError(f"Jolpica HTTP {resp.status_code} on {url}: {resp.text[:200]}")

        raise RuntimeError(f"Unreachable retry exhaustion for {url}")

    def fetch_paginated(
        self,
        endpoint: str,
        cache_name: str,
        table_key: str,
        list_key: str,
        force_refresh: bool = False,
    ) -> list[dict[str, Any]]:
        """Fetch all pages of a Jolpica list endpoint and cache the merged items to disk.

        Because Jolpica splits nested race records across pages (e.g., race 5 might have
        drivers 1-12 on page 1 and drivers 13-20 on page 2), we save the raw list of pages
        so downstream parsers can merge rows by (season, round) cleanly without losing data.
        """
        cache_path = self.cache_dir / f"{cache_name}.json"
        if cache_path.exists() and not force_refresh:
            with cache_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

        pages: list[dict[str, Any]] = []
        offset = 0
        total = None

        while total is None or offset < total:
            data = self._get_json(
                endpoint,
                params={"limit": JOLPICA_PAGE_LIMIT, "offset": offset},
            )
            mrdata = data.get("MRData", {})
            total = int(mrdata.get("total", 0))
            items = mrdata.get(table_key, {}).get(list_key, [])
            pages.append(data)

            if not items or total == 0:
                break
            offset += JOLPICA_PAGE_LIMIT

        with cache_path.open("w", encoding="utf-8") as fh:
            json.dump(pages, fh)
        return pages

    def fetch_season_results(
        self, season: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch all race results for a given season."""
        return self.fetch_paginated(
            endpoint=f"{season}/results.json",
            cache_name=f"results_{season}",
            table_key="RaceTable",
            list_key="Races",
            force_refresh=force_refresh,
        )

    def fetch_season_qualifying(
        self, season: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch all qualifying results for a given season."""
        return self.fetch_paginated(
            endpoint=f"{season}/qualifying.json",
            cache_name=f"qualifying_{season}",
            table_key="RaceTable",
            list_key="Races",
            force_refresh=force_refresh,
        )

    def fetch_season_schedule(
        self, season: int, force_refresh: bool = False
    ) -> list[dict[str, Any]]:
        """Fetch the race schedule (dates, rounds, circuits) for a season."""
        return self.fetch_paginated(
            endpoint=f"{season}/races.json",
            cache_name=f"schedule_{season}",
            table_key="RaceTable",
            list_key="Races",
            force_refresh=force_refresh,
        )

    def fetch_circuits(self, force_refresh: bool = False) -> list[dict[str, Any]]:
        """Fetch all circuits with latitude/longitude metadata."""
        return self.fetch_paginated(
            endpoint="circuits.json",
            cache_name="circuits",
            table_key="CircuitTable",
            list_key="Circuits",
            force_refresh=force_refresh,
        )

    def fetch_round_qualifying(
        self, season: int, round_num: int, force_refresh: bool = True
    ) -> list[dict[str, Any]]:
        """Fetch qualifying for a specific round (used for live Saturday-evening predictions)."""
        return self.fetch_paginated(
            endpoint=f"{season}/{round_num}/qualifying.json",
            cache_name=f"qualifying_{season}_r{round_num}",
            table_key="RaceTable",
            list_key="Races",
            force_refresh=force_refresh,
        )


def collect_all_jolpica(
    start_season: int = START_SEASON,
    end_season: int = END_SEASON,
    force_refresh: bool = False,
) -> dict[str, int]:
    """Download and cache circuits, schedules, results, and qualifying across seasons."""
    client = JolpicaClient()
    summary = {"circuits_pages": 0, "seasons_fetched": 0}

    print("[jolpica] Fetching circuits...")
    circuits_pages = client.fetch_circuits(force_refresh=force_refresh)
    summary["circuits_pages"] = len(circuits_pages)

    for season in range(start_season, end_season + 1):
        print(f"[jolpica] Fetching season {season} (schedule, results, qualifying)...")
        client.fetch_season_schedule(season, force_refresh=force_refresh)
        client.fetch_season_results(season, force_refresh=force_refresh)
        client.fetch_season_qualifying(season, force_refresh=force_refresh)
        summary["seasons_fetched"] += 1

    print(f"[jolpica] Done. Cached {summary['seasons_fetched']} seasons.")
    return summary


if __name__ == "__main__":
    collect_all_jolpica()

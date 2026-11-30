"""RSS news collector for the post-model live adjustment layer.

Design rules:
- Uses only public F1 RSS feeds via `feedparser`.
- Strictly filters articles to `as_of_time - lookback_days <= published_at <= as_of_time`
  so no post-prediction article can ever leak in.
- Deduplicates by normalized URL and normalized title.
- Caches every fetched batch to `data/raw/news/` so every prediction is reproducible.
- Never blocks a prediction: if feeds fail or are unreachable, returns an empty list with a notice.
"""

from __future__ import annotations

import email.utils
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import feedparser

from src.config import NEWS_CACHE_DIR, NEWS_LOOKBACK_DAYS, NEWS_RSS_FEEDS


def _normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def _parse_entry_timestamp(entry: Any) -> datetime | None:
    """Parse an RSS entry's publication timestamp into a UTC datetime."""
    if getattr(entry, "published_parsed", None):
        tp = entry.published_parsed
        return datetime(tp.tm_year, tp.tm_mon, tp.tm_mday, tp.tm_hour, tp.tm_min, tp.tm_sec, tzinfo=timezone.utc)
    raw = entry.get("published") or entry.get("updated")
    if raw:
        try:
            dt = email.utils.parsedate_to_datetime(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None
    return None


def filter_and_deduplicate_articles(
    articles: list[dict[str, Any]],
    as_of_time: datetime,
    lookback_days: int = NEWS_LOOKBACK_DAYS,
) -> list[dict[str, Any]]:
    """Keep only articles published in [as_of_time - lookback_days, as_of_time], deduplicated."""
    if as_of_time.tzinfo is None:
        as_of_time = as_of_time.replace(tzinfo=timezone.utc)
    cutoff_start = as_of_time - timedelta(days=lookback_days)

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    kept: list[dict[str, Any]] = []

    for art in articles:
        pub_raw = art.get("published_at")
        if not pub_raw:
            continue
        pub_dt = (
            pub_raw
            if isinstance(pub_raw, datetime)
            else datetime.fromisoformat(str(pub_raw).replace("Z", "+00:00"))
        )
        if pub_dt.tzinfo is None:
            pub_dt = pub_dt.replace(tzinfo=timezone.utc)

        # Hard temporal guard: ignore anything published after as_of_time or older than lookback
        if pub_dt > as_of_time or pub_dt < cutoff_start:
            continue

        url_key = str(art.get("url", "")).strip().lower().rstrip("/")
        title_key = _normalize_title(str(art.get("title", "")))
        if (url_key and url_key in seen_urls) or (title_key and title_key in seen_titles):
            continue

        if url_key:
            seen_urls.add(url_key)
        if title_key:
            seen_titles.add(title_key)

        kept.append(
            {
                "title": str(art.get("title", "")).strip(),
                "summary": str(art.get("summary", "")).strip(),
                "url": str(art.get("url", "")).strip(),
                "source": str(art.get("source", "unknown")).strip(),
                "published_at": pub_dt.isoformat(),
            }
        )

    kept.sort(key=lambda x: x["published_at"], reverse=True)
    return kept


def fetch_recent_news(
    as_of_time: datetime | None = None,
    lookback_days: int = NEWS_LOOKBACK_DAYS,
    feeds: list[dict[str, str]] | None = None,
    cache_dir: Path = NEWS_CACHE_DIR,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Fetch, filter, deduplicate, and cache F1 RSS articles up to `as_of_time`."""
    if as_of_time is None:
        as_of_time = datetime.now(timezone.utc)
    elif as_of_time.tzinfo is None:
        as_of_time = as_of_time.replace(tzinfo=timezone.utc)

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"news_{as_of_time.strftime('%Y-%m-%d_%H%M')}Z.json"

    if use_cache and cache_file.exists():
        with cache_file.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    feed_list = feeds if feeds is not None else NEWS_RSS_FEEDS
    raw_articles: list[dict[str, Any]] = []
    failed_feeds: list[str] = []

    for feed in feed_list:
        try:
            parsed = feedparser.parse(feed["url"])
            if not getattr(parsed, "entries", None):
                failed_feeds.append(feed["name"])
                continue
            for entry in parsed.entries:
                pub_dt = _parse_entry_timestamp(entry)
                if pub_dt is None:
                    continue
                summary = re.sub(r"<[^>]+>", " ", str(entry.get("summary", ""))).strip()
                raw_articles.append(
                    {
                        "title": str(entry.get("title", "")).strip(),
                        "summary": summary,
                        "url": str(entry.get("link", "")).strip(),
                        "source": feed["name"],
                        "published_at": pub_dt.isoformat(),
                    }
                )
        except Exception:
            failed_feeds.append(feed["name"])

    if failed_feeds and not raw_articles:
        print(f"[news] Notice: could not fetch any RSS feeds ({', '.join(failed_feeds)}). Running pure model.")
        return []

    filtered = filter_and_deduplicate_articles(raw_articles, as_of_time=as_of_time, lookback_days=lookback_days)
    with cache_file.open("w", encoding="utf-8") as fh:
        json.dump(filtered, fh, indent=2)
    return filtered


if __name__ == "__main__":
    arts = fetch_recent_news(use_cache=False)
    print(f"[news] Fetched {len(arts)} deduplicated articles within last {NEWS_LOOKBACK_DAYS} days.")
    for a in arts[:5]:
        print(f"  - [{a['source']}] {a['published_at'][:16]} | {a['title']}")

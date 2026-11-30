"""Structured news signal extraction and capped post-model probability nudging.

Why post-model and capped?
Because there is no leak-free archive of Saturday-evening F1 news for 2014–2025, we cannot
learn a news weight from historical data. Instead, we apply small, hand-set log-odds
nudges strictly capped at `±NEWS_MAX_ABS_NUDGE` (±0.10, ~±10% relative probability), prevent
double-counting facts already in the model (e.g., grid penalties already reflected in `grid`),
and log both pure-model and news-adjusted predictions to `data/predictions_log.csv`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    NEWS_MAX_ABS_NUDGE,
    NEWS_SIGNAL_STRENGTH,
    PREDICTIONS_LOG_PATH,
    PROBABILITY_FLOOR,
)
from src.models import normalize_race_probabilities


@dataclass
class NewsSignal:
    driver_or_team: str
    entity_type: str  # "driver" or "constructor" or "race"
    signal_type: str
    direction: int  # +1 or -1
    confidence: float  # 0.0 to 1.0
    source: str
    published_at: str
    article_url: str
    title: str
    skipped_reason: str | None = None

    def raw_nudge(self) -> float:
        strength = NEWS_SIGNAL_STRENGTH.get(self.signal_type, 0.0)
        return float(self.direction) * float(self.confidence) * float(strength)


# Rule-based keyword patterns (transparent, reproducible, zero API key required).
# Limitation: keyword rules can miss subtle sarcasm or complex multi-driver quotes;
# confidence values are deliberately kept conservative (0.4-0.8) to reflect this.
SIGNAL_RULES: list[tuple[str, int, float, tuple[str, ...]]] = [
    (
        "driver_health_or_replacement",
        -1,
        0.80,
        (
            "illness",
            "sick",
            "appendicitis",
            "injury",
            "injured",
            "medical",
            "reserve driver",
            "replaces",
            "ruled out",
            "unwell",
            "fever",
        ),
    ),
    (
        "penalty_or_grid_drop",
        -1,
        0.75,
        (
            "grid penalty",
            "grid drop",
            "engine penalty",
            "gearbox penalty",
            "pit lane start",
            "pit-lane start",
            "new power unit",
            "disqualified from qualifying",
            "breach of parc ferme",
        ),
    ),
    (
        "reliability_concern",
        -1,
        0.60,
        (
            "reliability concern",
            "steering wheel issue",
            "engine issue",
            "gearbox issue",
            "hydraulic issue",
            "brake issue",
            "overheating",
            "power unit problem",
            "technical issue",
            "mechanical issue",
            "suspected leak",
        ),
    ),
    (
        "upgrade_package",
        +1,
        0.55,
        (
            "major upgrade",
            "upgrade package works",
            "strong upgrade",
            "breakthrough upgrade",
            "new floor delivers",
            "pace boost from upgrade",
        ),
    ),
    (
        "upgrade_package",
        -1,
        0.55,
        (
            "upgrade backfires",
            "reverts to old spec",
            "abandons upgrade",
            "upgrade struggles",
            "bouncing returns",
        ),
    ),
    (
        "weather_warning",
        -1,
        0.50,
        (
            "heavy rain forecast",
            "storm warning",
            "monsoon",
            "torrential rain",
            "wet race expected",
            "thunderstorm",
        ),
    ),
    (
        "strategy_or_pace_comment",
        +1,
        0.40,
        (
            "confident of race pace",
            "strong long-run pace",
            "tyre degradation looks good",
            "best car on long runs",
        ),
    ),
    (
        "strategy_or_pace_comment",
        -1,
        0.40,
        (
            "struggling with tyre degradation",
            "poor long-run pace",
            "painful weekend",
            "lacks race pace",
            "atrocious",
        ),
    ),
]


def _build_entity_matchers(grid_df: pd.DataFrame) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build lookup maps of driver_id -> aliases and constructor_id -> aliases from the grid."""
    driver_aliases: dict[str, list[str]] = {}
    constructor_aliases: dict[str, list[str]] = {}

    for row in grid_df.itertuples(index=False):
        d_id = str(row.driver_id)
        d_name = str(getattr(row, "driver_name", d_id))
        aliases = [d_name.lower()]
        parts = d_name.lower().split()
        if len(parts) >= 2 and len(parts[-1]) >= 4:
            aliases.append(parts[-1])  # surname (e.g., "verstappen", "hamilton", "russell")
        driver_aliases[d_id] = list(dict.fromkeys(aliases))

        c_id = str(row.constructor_id)
        c_name = str(getattr(row, "constructor_name", c_id))
        c_aliases = [c_name.lower(), c_id.replace("_", " ").lower()]
        # Common short team names
        if "red bull" in c_name.lower():
            c_aliases.append("red bull")
        if "aston martin" in c_name.lower():
            c_aliases.append("aston martin")
        constructor_aliases[c_id] = list(dict.fromkeys(c_aliases))

    return driver_aliases, constructor_aliases


def _mentions_alias(text_lower: str, aliases: list[str]) -> bool:
    for alias in aliases:
        if len(alias) < 4:
            continue
        if re.search(rf"\b{re.escape(alias)}\b", text_lower):
            return True
    return False


def extract_signals(
    articles: list[dict[str, Any]],
    grid_df: pd.DataFrame,
) -> list[NewsSignal]:
    """Extract structured per-driver and per-constructor signals from RSS articles."""
    driver_aliases, constructor_aliases = _build_entity_matchers(grid_df)
    signals: list[NewsSignal] = []

    for art in articles:
        text = f"{art.get('title', '')} {art.get('summary', '')}".lower()
        source = str(art.get("source", "unknown"))
        pub = str(art.get("published_at", ""))
        url = str(art.get("url", ""))
        title = str(art.get("title", ""))

        matched_rules: list[tuple[str, int, float]] = []
        for sig_type, direction, conf, keywords in SIGNAL_RULES:
            if any(kw in text for kw in keywords):
                matched_rules.append((sig_type, direction, conf))

        if not matched_rules:
            continue

        matched_drivers = [d_id for d_id, als in driver_aliases.items() if _mentions_alias(text, als)]
        matched_teams = [c_id for c_id, als in constructor_aliases.items() if _mentions_alias(text, als)]

        for sig_type, direction, conf in matched_rules:
            if sig_type == "weather_warning":
                signals.append(
                    NewsSignal(
                        driver_or_team="race_field",
                        entity_type="race",
                        signal_type=sig_type,
                        direction=direction,
                        confidence=conf,
                        source=source,
                        published_at=pub,
                        article_url=url,
                        title=title,
                    )
                )
                continue

            if matched_drivers:
                for d_id in matched_drivers:
                    signals.append(
                        NewsSignal(
                            driver_or_team=d_id,
                            entity_type="driver",
                            signal_type=sig_type,
                            direction=direction,
                            confidence=conf,
                            source=source,
                            published_at=pub,
                            article_url=url,
                            title=title,
                        )
                    )
            elif matched_teams:
                # Apply team-level news (e.g. upgrade or reliability) to the constructor
                for c_id in matched_teams:
                    signals.append(
                        NewsSignal(
                            driver_or_team=c_id,
                            entity_type="constructor",
                            signal_type=sig_type,
                            direction=direction,
                            confidence=conf * 0.8,  # slightly more diffuse at team level
                            source=source,
                            published_at=pub,
                            article_url=url,
                            title=title,
                        )
                    )

    return signals


def apply_news_adjustments(
    race_pred_df: pd.DataFrame,
    signals: list[NewsSignal],
    max_abs_nudge: float = NEWS_MAX_ABS_NUDGE,
    floor: float = PROBABILITY_FLOOR,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply capped log-odds nudges to `model_probability` and return traceable explanations.

    Double-counting prevention:
    - `penalty_or_grid_drop` is skipped for any driver whose `grid > quali_pos` (already in model).
    - `weather_warning` is skipped if `pre_race_rain_flag == 1.0` (already in weather features).
    """
    out = race_pred_df.copy()
    if "model_probability" not in out.columns:
        out["model_probability"] = out["win_probability"].astype(float)

    if not signals:
        out["news_nudge_log_odds"] = 0.0
        out["news_adjustment"] = 0.0
        out["win_probability"] = out["model_probability"].astype(float)
        return out, []

    # Build per-driver lookup for double-counting checks
    driver_has_grid_penalty: dict[str, bool] = {}
    for row in out.itertuples(index=False):
        grid = getattr(row, "grid", np.nan)
        qpos = getattr(row, "quali_pos", np.nan)
        driver_has_grid_penalty[str(row.driver_id)] = bool(
            pd.notna(grid) and pd.notna(qpos) and float(grid) > float(qpos)
        )

    rain_already_in_model = bool(
        "pre_race_rain_flag" in out.columns and (out["pre_race_rain_flag"].fillna(0) >= 1.0).any()
    )

    # Accumulate raw nudges per driver and keep full audit trail
    raw_nudges: dict[str, float] = {str(d): 0.0 for d in out["driver_id"]}
    explanations: list[dict[str, Any]] = []

    team_to_drivers: dict[str, list[str]] = (
        out.groupby("constructor_id")["driver_id"].apply(lambda s: [str(x) for x in s]).to_dict()
    )

    for sig in signals:
        if sig.entity_type == "race" and sig.signal_type == "weather_warning":
            if rain_already_in_model:
                sig.skipped_reason = "already_in_weather_feature"
                explanations.append(asdict(sig))
                continue
            # Slight boost to drivers with positive historical wet-weather skill
            if "driver_wet_skill_delta" in out.columns:
                for row in out.itertuples(index=False):
                    ws = float(getattr(row, "driver_wet_skill_delta", 0.0) or 0.0)
                    if abs(ws) > 0.5:
                        nudge = np.sign(ws) * abs(sig.raw_nudge()) * 0.5
                        raw_nudges[str(row.driver_id)] += float(nudge)
            explanations.append(asdict(sig))
            continue

        target_drivers = (
            [sig.driver_or_team]
            if sig.entity_type == "driver"
            else team_to_drivers.get(sig.driver_or_team, [])
        )

        for d_id in target_drivers:
            if d_id not in raw_nudges:
                continue
            if sig.signal_type == "penalty_or_grid_drop" and driver_has_grid_penalty.get(d_id, False):
                rec = asdict(sig)
                rec["driver_or_team"] = d_id
                rec["skipped_reason"] = "grid_penalty_already_in_model"
                explanations.append(rec)
                continue

            nudge = sig.raw_nudge()
            raw_nudges[d_id] += nudge
            rec = asdict(sig)
            rec["driver_or_team"] = d_id
            rec["applied_raw_nudge"] = round(nudge, 4)
            explanations.append(rec)

    # Cap total log-odds nudge per driver at ±max_abs_nudge
    capped_nudges = np.array(
        [
            float(np.clip(raw_nudges[str(d)], -max_abs_nudge, max_abs_nudge))
            for d in out["driver_id"]
        ],
        dtype=float,
    )

    base_p = out["model_probability"].values.astype(float)
    adjusted_unnorm = base_p * np.exp(capped_nudges)
    final_p = normalize_race_probabilities(out, adjusted_unnorm, floor=floor)

    out["news_nudge_log_odds"] = capped_nudges
    out["win_probability"] = final_p
    out["news_adjustment"] = out["win_probability"] - out["model_probability"]
    return out, explanations


def log_prediction(
    race_pred_df: pd.DataFrame,
    prediction_date: str,
    use_news: bool,
    log_path: Path = PREDICTIONS_LOG_PATH,
) -> Path:
    """Append a live prediction snapshot to `data/predictions_log.csv` for forward testing."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    rows = pd.DataFrame(
        {
            "prediction_date": prediction_date,
            "season": race_pred_df["season"].values,
            "round": race_pred_df["round"].values,
            "race_name": race_pred_df["race_name"].values,
            "driver_id": race_pred_df["driver_id"].values,
            "driver": race_pred_df["driver_name"].values,
            "constructor": race_pred_df["constructor_name"].values,
            "grid": race_pred_df["grid"].values,
            "use_news": bool(use_news),
            "model_probability": race_pred_df["model_probability"].values,
            "news_adjustment": race_pred_df["news_adjustment"].values,
            "win_probability": race_pred_df["win_probability"].values,
            "actual_won": np.nan,  # filled after the race for honest forward evaluation
        }
    )

    header = not log_path.exists()
    rows.to_csv(log_path, mode="a", header=header, index=False)
    return log_path

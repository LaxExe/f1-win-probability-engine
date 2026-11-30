"""Leak-free feature engineering for the F1 Win-Probability Engine.

Every historical feature for a race on `race_date` is computed strictly from races with
`race_date < current_race_date`. Same-weekend pre-race information (grid, qualifying,
weather, practice) is allowed; race-day outcomes (`finish_pos`, `points`, `status`, `won`)
are never touched for the target race.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.collect_fastf1 import PRACTICE_TABLE_PATH
from src.collect_weather import WEATHER_TABLE_PATH
from src.config import (
    ELO_INITIAL_RATING,
    FEATURES_PATH,
    MECHANICAL_DNF_KEYWORDS,
    PROCESSED_DIR,
    RACE_DRIVER_PATH,
    get_regulation_era,
)
from src.ratings import compute_elo_ratings, get_pre_race_elo_snapshot

# Neutral priors for rookies or drivers with no prior history at a circuit
DEFAULT_AVG_FINISH = 11.5
DEFAULT_AVG_POINTS = 2.0
DEFAULT_DNF_RATE = 0.12

# Feature groups for modeling and ablation studies
FEATURE_GROUPS: dict[str, list[str]] = {
    "grid_quali": [
        "grid",
        "grid_inv",
        "is_front_row",
        "grid_is_pitlane",
        "quali_pos",
        "gap_to_pole",
        "gap_to_pole_pct",
        "quali_vs_teammate",
        "grid_penalty_delta",
    ],
    "driver_form": [
        "driver_avg_finish_3",
        "driver_avg_finish_5",
        "driver_weighted_finish_5",
        "driver_avg_points_3",
        "driver_avg_points_5",
        "driver_win_rate_last10",
    ],
    "constructor_form": [
        "constructor_avg_finish_3",
        "constructor_avg_finish_5",
        "constructor_weighted_finish_5",
        "constructor_avg_points_3",
        "constructor_avg_points_5",
        "constructor_win_rate_last10",
    ],
    "reliability": [
        "constructor_mech_dnf_rate_season",
        "driver_dnf_rate_last10",
    ],
    "season_context": [
        "driver_season_points_pre",
        "driver_championship_pos_pre",
        "constructor_season_points_pre",
        "constructor_championship_pos_pre",
        "round_number",
    ],
    "track_history": [
        "driver_circuit_avg_finish",
        "driver_circuit_wins",
        "driver_circuit_starts",
        "constructor_circuit_avg_finish",
    ],
    "elo_ratings": [
        "driver_elo_pre",
        "constructor_elo_pre",
        "driver_elo_rel_field",
        "constructor_elo_rel_field",
    ],
    "era": [
        "era_hybrid",
        "era_ground_effect",
        "era_2026_plus",
    ],
}

CORE_FEATURE_COLS: list[str] = [col for cols in FEATURE_GROUPS.values() for col in cols]

WEATHER_FEATURE_COLS: list[str] = [
    "pre_race_temp_c",
    "pre_race_humidity_pct",
    "pre_race_wind_kph",
    "pre_race_rain_flag",
    "driver_wet_skill_delta",
]

PRACTICE_FEATURE_COLS: list[str] = [
    "practice_gap_to_fastest",
    "practice_gap_pct",
]

ALL_FEATURE_COLS: list[str] = CORE_FEATURE_COLS + WEATHER_FEATURE_COLS + PRACTICE_FEATURE_COLS


def is_mechanical_dnf(status: str | None) -> int:
    """Return 1 if a Jolpica status string indicates a mechanical/car reliability DNF."""
    if not status or not isinstance(status, str):
        return 0
    s = status.lower()
    if s == "finished" or s.startswith("+") or "lap" in s:
        return 0
    if any(word in s for word in ("collision", "accident", "spun", "crash", "damage", "puncture", "disqualified")):
        return 0
    return int(any(kw in s for kw in MECHANICAL_DNF_KEYWORDS))


def is_any_dnf(status: str | None) -> int:
    """Return 1 if the driver did not finish the race."""
    if not status or not isinstance(status, str):
        return 0
    s = status.lower()
    if s == "finished" or s.startswith("+") or "lap" in s:
        return 0
    return 1


def _weighted_mean(values: np.ndarray) -> float:
    """Exponentially recency-weighted mean (most recent item has highest weight)."""
    if len(values) == 0:
        return np.nan
    weights = np.power(1.4, np.arange(len(values), dtype=float))
    return float(np.sum(values * weights) / np.sum(weights))


def _add_weekend_quali_features(race_df: pd.DataFrame) -> pd.DataFrame:
    """Compute same-weekend pre-race grid & qualifying features (no outcome columns used)."""
    out = race_df.copy()
    out["grid"] = out["grid"].fillna(out["quali_pos"]).fillna(20.0).astype(float)
    out["quali_pos"] = out["quali_pos"].fillna(out["grid"]).fillna(20.0).astype(float)
    out["grid_inv"] = 1.0 / np.maximum(out["grid"], 1.0)
    out["is_front_row"] = (out["grid"] <= 2).astype(float)
    if "grid_is_pitlane" not in out.columns:
        out["grid_is_pitlane"] = 0.0
    else:
        out["grid_is_pitlane"] = out["grid_is_pitlane"].fillna(0).astype(float)

    # Gap to pole: if a driver set no qualifying time (e.g., crash in Q1), impute with race 90th pct
    if "gap_to_pole" not in out.columns:
        out["gap_to_pole"] = np.nan
    if "gap_to_pole_pct" not in out.columns:
        out["gap_to_pole_pct"] = np.nan

    race_gap_fill = out["gap_to_pole"].quantile(0.90) if out["gap_to_pole"].notna().any() else 2.5
    race_pct_fill = out["gap_to_pole_pct"].quantile(0.90) if out["gap_to_pole_pct"].notna().any() else 2.8
    out["gap_to_pole"] = out["gap_to_pole"].fillna(race_gap_fill).clip(lower=0.0, upper=10.0)
    out["gap_to_pole_pct"] = out["gap_to_pole_pct"].fillna(race_pct_fill).clip(lower=0.0, upper=12.0)

    # Qualifying position relative to teammate (negative = beat teammate)
    teammate_quali_mean = out.groupby("constructor_id")["quali_pos"].transform("mean")
    # For a 2-car team, (pos - mean) * 2 == pos - teammate_pos
    team_counts = out.groupby("constructor_id")["quali_pos"].transform("count")
    out["quali_vs_teammate"] = np.where(
        team_counts >= 2,
        (out["quali_pos"] - teammate_quali_mean) * (team_counts / (team_counts - 1)),
        0.0,
    )
    out["grid_penalty_delta"] = out["grid"] - out["quali_pos"]
    return out


def build_features_for_race(
    race_grid_df: pd.DataFrame,
    history_df: pd.DataFrame,
    driver_elo_map: dict[str, float] | None = None,
    constructor_elo_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build all leak-free features for a single race using ONLY `history_df` dated strictly before it.

    This shared function is used both in historical dataset building and in live `predict(race, date)`
    so training and inference are guaranteed to compute identical features.
    """
    race_date = pd.to_datetime(race_grid_df["race_date"].iloc[0])
    season = int(race_grid_df["season"].iloc[0])
    rnd = int(race_grid_df["round"].iloc[0])
    circuit_id = str(race_grid_df["circuit_id"].iloc[0])

    # Hard leakage guard: filter history strictly before race_date
    hist = history_df[pd.to_datetime(history_df["race_date"]) < race_date].copy()
    if not hist.empty:
        hist = hist.sort_values(["race_date", "season", "round"])
        if "mech_dnf" not in hist.columns:
            hist["mech_dnf"] = hist["status"].map(is_mechanical_dnf)
        if "any_dnf" not in hist.columns:
            hist["any_dnf"] = hist["status"].map(is_any_dnf)

    out = _add_weekend_quali_features(race_grid_df)
    out["round_number"] = float(rnd)

    # Era flags
    era = get_regulation_era(season)
    out["era_hybrid"] = float(era == "hybrid_2014_2021")
    out["era_ground_effect"] = float(era == "ground_effect_2022_2025")
    out["era_2026_plus"] = float(era == "new_era_2026_plus")

    # Pre-race Elo snapshot if not passed in
    if driver_elo_map is None or constructor_elo_map is None:
        driver_elo_map, constructor_elo_map = get_pre_race_elo_snapshot(hist, target_season=season)

    # Pre-race season standings (computed strictly from prior races in the same season)
    season_hist = hist[hist["season"] == season] if not hist.empty else pd.DataFrame()
    if not season_hist.empty:
        d_pts = season_hist.groupby("driver_id")["points"].sum()
        d_ranks = d_pts.rank(ascending=False, method="min")
        c_pts = season_hist.groupby("constructor_id")["points"].sum()
        c_ranks = c_pts.rank(ascending=False, method="min")
        c_mech_dnf = season_hist.groupby("constructor_id")["mech_dnf"].mean()
    else:
        d_pts, d_ranks, c_pts, c_ranks, c_mech_dnf = (
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float),
        )

    # Pre-race constructor race-level aggregates (one entry per team per past race)
    if not hist.empty:
        team_race_hist = (
            hist.groupby(["race_date", "season", "round", "constructor_id", "circuit_id"], as_index=False)
            .agg(
                team_finish=("finish_pos", "mean"),
                team_points=("points", "sum"),
                team_won=("won", "max"),
            )
            .sort_values(["race_date", "season", "round"])
        )
    else:
        team_race_hist = pd.DataFrame()

    # Pre-compute Elo for this race's field
    d_elos = np.array([driver_elo_map.get(d, ELO_INITIAL_RATING) for d in out["driver_id"]], dtype=float)
    c_elos = np.array([constructor_elo_map.get(c, ELO_INITIAL_RATING) for c in out["constructor_id"]], dtype=float)
    out["driver_elo_pre"] = d_elos
    out["constructor_elo_pre"] = c_elos
    out["driver_elo_rel_field"] = d_elos - np.mean(d_elos)
    out["constructor_elo_rel_field"] = c_elos - np.mean(c_elos)

    # Per-driver and per-constructor historical rolling stats
    feature_rows: list[dict[str, float]] = []
    for _, row in out.iterrows():
        d_id = row["driver_id"]
        c_id = row["constructor_id"]

        d_hist = hist[hist["driver_id"] == d_id] if not hist.empty else pd.DataFrame()
        c_hist = (
            team_race_hist[team_race_hist["constructor_id"] == c_id]
            if not team_race_hist.empty
            else pd.DataFrame()
        )

        # Driver form
        if not d_hist.empty:
            fin_3 = d_hist["finish_pos"].tail(3).values
            fin_5 = d_hist["finish_pos"].tail(5).values
            pts_3 = d_hist["points"].tail(3).values
            pts_5 = d_hist["points"].tail(5).values
            d_avg_fin_3 = float(np.mean(fin_3))
            d_avg_fin_5 = float(np.mean(fin_5))
            d_w_fin_5 = _weighted_mean(fin_5)
            d_avg_pts_3 = float(np.mean(pts_3))
            d_avg_pts_5 = float(np.mean(pts_5))
            d_win_10 = float(d_hist["won"].tail(10).mean())
            d_dnf_10 = float(d_hist["any_dnf"].tail(10).mean())
        else:
            d_avg_fin_3 = DEFAULT_AVG_FINISH
            d_avg_fin_5 = DEFAULT_AVG_FINISH
            d_w_fin_5 = DEFAULT_AVG_FINISH
            d_avg_pts_3 = DEFAULT_AVG_POINTS
            d_avg_pts_5 = DEFAULT_AVG_POINTS
            d_win_10 = 0.0
            d_dnf_10 = DEFAULT_DNF_RATE

        # Constructor form
        if not c_hist.empty:
            c_fin_3 = c_hist["team_finish"].tail(3).values
            c_fin_5 = c_hist["team_finish"].tail(5).values
            c_pts_3 = c_hist["team_points"].tail(3).values
            c_pts_5 = c_hist["team_points"].tail(5).values
            c_avg_fin_3 = float(np.mean(c_fin_3))
            c_avg_fin_5 = float(np.mean(c_fin_5))
            c_w_fin_5 = _weighted_mean(c_fin_5)
            c_avg_pts_3 = float(np.mean(c_pts_3))
            c_avg_pts_5 = float(np.mean(c_pts_5))
            c_win_10 = float(c_hist["team_won"].tail(10).mean())
        else:
            c_avg_fin_3 = DEFAULT_AVG_FINISH
            c_avg_fin_5 = DEFAULT_AVG_FINISH
            c_w_fin_5 = DEFAULT_AVG_FINISH
            c_avg_pts_3 = DEFAULT_AVG_POINTS * 2.0
            c_avg_pts_5 = DEFAULT_AVG_POINTS * 2.0
            c_win_10 = 0.0

        # Track history (prior years at this circuit)
        d_circ = d_hist[d_hist["circuit_id"] == circuit_id] if not d_hist.empty else pd.DataFrame()
        c_circ = c_hist[c_hist["circuit_id"] == circuit_id] if not c_hist.empty else pd.DataFrame()
        d_circ_avg = float(d_circ["finish_pos"].mean()) if not d_circ.empty else DEFAULT_AVG_FINISH
        d_circ_wins = float(d_circ["won"].sum()) if not d_circ.empty else 0.0
        d_circ_starts = float(len(d_circ))
        c_circ_avg = float(c_circ["team_finish"].mean()) if not c_circ.empty else DEFAULT_AVG_FINISH

        # Wet-weather skill: driver's historical over/under-performance (grid - finish_pos)
        # strictly in PRIOR wet races vs their dry-race baseline (positive = stronger in wet)
        if not d_hist.empty and "race_day_is_wet" in d_hist.columns:
            wet_races = d_hist[d_hist["race_day_is_wet"] == 1.0]
            dry_races = d_hist[d_hist["race_day_is_wet"] == 0.0]
            if len(wet_races) >= 2 and len(dry_races) >= 2:
                wet_gain = float((wet_races["grid"] - wet_races["finish_pos"]).mean())
                dry_gain = float((dry_races["grid"] - dry_races["finish_pos"]).mean())
                wet_skill = wet_gain - dry_gain
            else:
                wet_skill = 0.0
        else:
            wet_skill = 0.0

        feature_rows.append(
            {
                "driver_avg_finish_3": d_avg_fin_3,
                "driver_avg_finish_5": d_avg_fin_5,
                "driver_weighted_finish_5": d_w_fin_5,
                "driver_avg_points_3": d_avg_pts_3,
                "driver_avg_points_5": d_avg_pts_5,
                "driver_win_rate_last10": d_win_10,
                "constructor_avg_finish_3": c_avg_fin_3,
                "constructor_avg_finish_5": c_avg_fin_5,
                "constructor_weighted_finish_5": c_w_fin_5,
                "constructor_avg_points_3": c_avg_pts_3,
                "constructor_avg_points_5": c_avg_pts_5,
                "constructor_win_rate_last10": c_win_10,
                "constructor_mech_dnf_rate_season": float(c_mech_dnf.get(c_id, DEFAULT_DNF_RATE)),
                "driver_dnf_rate_last10": d_dnf_10,
                "driver_season_points_pre": float(d_pts.get(d_id, 0.0)),
                "driver_championship_pos_pre": float(d_ranks.get(d_id, 15.0)),
                "constructor_season_points_pre": float(c_pts.get(c_id, 0.0)),
                "constructor_championship_pos_pre": float(c_ranks.get(c_id, 8.0)),
                "driver_circuit_avg_finish": d_circ_avg,
                "driver_circuit_wins": d_circ_wins,
                "driver_circuit_starts": d_circ_starts,
                "constructor_circuit_avg_finish": c_circ_avg,
                "driver_wet_skill_delta": wet_skill,
            }
        )

    feat_df = pd.DataFrame(feature_rows, index=out.index)
    merged = pd.concat([out, feat_df], axis=1)
    # Ensure optional weather & practice columns exist even if not merged upstream
    for col in WEATHER_FEATURE_COLS + PRACTICE_FEATURE_COLS:
        if col not in merged.columns:
            merged[col] = np.nan
    return merged


def build_feature_table(
    race_driver_df: pd.DataFrame | None = None,
    save_path: str | None = None,
) -> pd.DataFrame:
    """Build the full leak-free feature table for all historical races."""
    if race_driver_df is None:
        race_driver_df = pd.read_parquet(RACE_DRIVER_PATH)

    df = race_driver_df.sort_values(["race_date", "season", "round", "driver_id"]).copy()
    df["race_date"] = pd.to_datetime(df["race_date"])
    df["mech_dnf"] = df["status"].map(is_mechanical_dnf)
    df["any_dnf"] = df["status"].map(is_any_dnf)

    # Merge cached pre-race weather (and prior race_day_is_wet tag) if available
    if WEATHER_TABLE_PATH.exists():
        wdf = pd.read_parquet(WEATHER_TABLE_PATH)
        wcols = [
            "season",
            "round",
            "pre_race_temp_c",
            "pre_race_humidity_pct",
            "pre_race_wind_kph",
            "pre_race_rain_flag",
            "forecast_rain_prob_pct",
            "race_day_is_wet",
        ]
        keep_wcols = [c for c in wcols if c in wdf.columns and c not in df.columns or c in ("season", "round")]
        if len(keep_wcols) > 2:
            df = df.merge(wdf[keep_wcols], on=["season", "round"], how="left")

    # Merge cached OpenF1/FastF1 practice pace if available
    if PRACTICE_TABLE_PATH.exists():
        pdf = pd.read_parquet(PRACTICE_TABLE_PATH)
        pcols = ["season", "round", "driver_code", "practice_gap_to_fastest", "practice_gap_pct"]
        keep_pcols = [c for c in pcols if c in pdf.columns and c not in df.columns or c in ("season", "round", "driver_code")]
        if len(keep_pcols) > 3 and "driver_code" in df.columns:
            df["driver_code_upper"] = df["driver_code"].astype(str).str.upper()
            pdf = pdf.copy()
            pdf["driver_code_upper"] = pdf["driver_code"].astype(str).str.upper()
            df = df.merge(
                pdf[["season", "round", "driver_code_upper", "practice_gap_to_fastest", "practice_gap_pct"]],
                on=["season", "round", "driver_code_upper"],
                how="left",
            ).drop(columns=["driver_code_upper"])

    # Pre-compute leak-free Elo ratings once across the full timeline (O(R) instead of O(R^2))
    elo_df, _, _ = compute_elo_ratings(df)
    elo_lookup = elo_df.set_index(["season", "round", "driver_id"])

    race_frames: list[pd.DataFrame] = []
    for (race_date, season, rnd), race_df in df.groupby(["race_date", "season", "round"], sort=True):
        hist = df[df["race_date"] < race_date]
        # Extract pre-race Elo snapshot for this exact race
        sub_elo = elo_lookup.loc[(int(season), int(rnd))]
        d_elo_map = sub_elo["driver_elo_pre"].to_dict()
        c_elo_map = {
            row["constructor_id"]: float(sub_elo.loc[row["driver_id"], "constructor_elo_pre"])
            for _, row in race_df.iterrows()
        }
        enriched = build_features_for_race(
            race_df,
            hist,
            driver_elo_map=d_elo_map,
            constructor_elo_map=c_elo_map,
        )
        race_frames.append(enriched)

    full = pd.concat(race_frames, ignore_index=True)
    full = full.sort_values(["race_date", "season", "round", "grid"]).reset_index(drop=True)

    target_path = FEATURES_PATH if save_path is None else save_path
    if target_path:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        full.to_parquet(target_path, index=False)
        print(f"[features] Built {len(full):,} rows × {len(CORE_FEATURE_COLS)} core features -> {target_path}")

    return full


if __name__ == "__main__":
    build_feature_table()

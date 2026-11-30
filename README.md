# F1 Win-Probability Engine

A leak-free, walk-forward Formula 1 win-probability engine that estimates **Saturday-evening** (post-qualifying, pre-race) win probabilities for every driver on the grid, summing to **100%**, with an optional, capped, traceable RSS news-adjustment layer.

---

## Architecture & Mental Model

Each Formula 1 Grand Prix is a single competition among ~20 drivers with **exactly one winner**. Rather than treating drivers as independent yes/no events, the engine scores every driver using only information available on Saturday evening, calibrates probabilities on held-out validation seasons, and normalizes within each race so probabilities sum to `1.0`:

```
Jolpica-F1 API ──┐
Open-Meteo ──────┼──► raw disk cache ──► race_driver table ──► 46 leak-free features ──► Ensemble (LogReg + Calibrated LightGBM)
OpenF1 (FP2/FP3) ┘     (data/raw/)        (5,589 rows,           (strictly < race_date)         │
                                           274 races)                                           ▼
                                                                                     Race-normalized model probabilities
                                                                                                │
RSS Feeds (4) ───────► timestamp filter & dedupe ──► structured signals ──► capped log-odds nudge (±0.10) ──► Final Win % (sums to 100%)
```

---

## Data Sources (100% Free, No API Keys Required)

| Need | Source | Coverage | Notes |
|---|---|---|---|
| Race results, qualifying, schedules, circuits | **Jolpica-F1 API** (`api.jolpi.ca/ergast/f1`) | 2014–2026 (274 races) | Throttled (~2.5 req/s), paginated (`limit=100`), `Retry-After` backoff on HTTP 429, cached to disk. |
| Weekend weather & forecasts | **Open-Meteo** (Archive, Historical Forecast, Live Forecast) | 2014–2026 (274 races) | Uses Saturday (qualifying-day) weather + Historical Forecast rain probability (2022+) for backtests; live Sunday forecast for upcoming races. |
| Free Practice pace (FP2/FP3) | **OpenF1 API** (`api.openf1.org/v1`) | 2023–2026 (85 races, 1,737 rows) | Keyless primary source (FastF1 3.10+ now prompts for F1 account credentials). |
| Pre-race news & paddock signals | **Public RSS Feeds** (BBC Sport F1, Autosport, Motorsport.com, RaceFans) | Live / upcoming races only | Parsed with `feedparser`, strictly filtered to `published_at <= prediction_time`, deduplicated, cached to `data/raw/news/`. |

---

## Quick Start

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(macOS users: LightGBM requires OpenMP — install once via `brew install libomp`.)*

### 2. Collect Data & Build Features
Every downloader caches raw responses to `data/raw/` and never re-downloads cached data:
```bash
python -m src.collect_jolpica              # 2014-2026 results, qualifying, schedules, circuits
python -m src.build_table                  # Build data/processed/race_driver.parquet
python -m src.collect_weather              # Open-Meteo weather across all 274 races
python -m src.collect_fastf1 --seasons 2023 2024 2025 2026  # OpenF1 practice pace
python -m src.features                     # Build 46 leak-free features + Elo ratings
```

### 3. Predict a Race (CLI & Python API)
```bash
# Past race backtest (news layer automatically disabled for historical races)
python -m src.predict --race "Monaco Grand Prix" --date 2025-05-24 --no-news

# Live Saturday-evening prediction (after qualifying is published)
python -m src.predict --race "Abu Dhabi Grand Prix" --date 2026-12-05 --log
```

Python API:
```python
from src.predict import predict

probs = predict("Monaco Grand Prix", "2025-05-24", use_news=False)
print(probs.head(5))
```

Sample output (`2025 Monaco Grand Prix`, actual winner: **Lando Norris** from P1):
```
=== F1 Win Probabilities: Monaco Grand Prix (as of 2025-05-24, mode=backtest) ===
         driver   constructor  grid model_pct news_adj win_pct
   Lando Norris       McLaren     1    46.06%   +0.00%  46.06%
  Oscar Piastri       McLaren     3    17.20%   +0.00%  17.20%
 Max Verstappen      Red Bull     4    16.88%   +0.00%  16.88%
Charles Leclerc       Ferrari     2    14.32%   +0.00%  14.32%
 Lewis Hamilton       Ferrari     7     2.12%   +0.00%   2.12%
```

If qualifying has not happened yet (e.g., running `--race "Abu Dhabi Grand Prix" --date 2026-12-05` before Saturday qualifying), `predict()` fails loudly with `QualifyingNotAvailableError`.

---

## Walk-Forward Evaluation Results (2019–2026, 174 Held-Out Races)

All models are evaluated using **strict walk-forward validation**: for each test season `Y`, the model trains exclusively on seasons `< Y` (never peeking at the same season's other races). Primary metric is **Winner Log Loss** (mean $-\ln p_{\text{winner}}$ across races; uniform 1/20 guessing = `2.9957`; lower is better).

| Model | Test Races | Winner Log Loss ↓ | Brier Score ↓ | Top-1 Acc ↑ | Top-3 Acc ↑ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Grid Baseline (lookup table) | 174 | 1.5385 | 0.6427 | 54.6% | 87.4% | 0.0044 |
| Logistic Regression (raw, 44 feat) | 174 | 1.2027 | 0.5829 | 54.0% | 93.1% | 0.0064 |
| Logistic Regression (temp-calibrated) | 174 | 1.2272 | 0.5871 | 54.0% | 93.1% | 0.0069 |
| Conditional Logit / Softmax (raw) | 174 | 1.2053 | 0.5797 | 54.6% | 90.8% | 0.0078 |
| LightGBM (raw, 46 feat) | 174 | 1.1991 | 0.5689 | 54.6% | 93.7% | 0.0115 |
| LightGBM (temp-calibrated) | 174 | 1.2012 | 0.5695 | 54.6% | 93.7% | 0.0107 |
| **Ensemble (LogReg + Calibrated LGBM)** | **174** | **1.1778** | **0.5681** | **55.7%** | **94.3%** | **0.0097** |

### Calibration Reliability Diagram
![Final Calibration Curve](reports/figures/final_calibration.png)

### Feature Ablation & Training Window Evidence

1. **Weather & Wet-Weather Skill (+5 features, 2019–2026, 174 races):**
   - Improved **every** model: Logistic Regression `1.2110 → 1.2027`, Conditional Logit `1.2237 → 1.2053`, LightGBM `1.2187 → 1.1919` (Brier `0.5835 → 0.5697`). **Kept.**
2. **OpenF1 Practice Pace (+2 features, 2024–2026, 70 races):**
   - Slightly hurt linear Logistic Regression (`1.2203 → 1.2238`) because pre-2023 missing values require median imputation.
   - Improved LightGBM (`1.2082 → 1.1690` with Weather + Practice) thanks to native `NaN` splitting. **Kept for LightGBM only.**
3. **Training Window (tested on 2024–2026, 70 races):**
   - `2014+` (`1.208–1.220` LL) and `2018+` (`1.217–1.219` LL) strongly outperformed `2022+` (`1.309–1.402` LL) because restricting to 2–3 seasons leaves too few winner events (~44–68 races).

---

## Capped Post-Model RSS News Layer

News is intentionally kept **outside** the trained ML model because no leak-free historical archive of Saturday-evening F1 news exists for 2014–2025. Instead:
- Collects articles from 4 public F1 RSS feeds published within the 3 days before `date` (strictly `published_at <= prediction_time`).
- Extracts structured signals across 6 categories (`driver_health_or_replacement`, `penalty_or_grid_drop`, `reliability_concern`, `upgrade_package`, `weather_warning`, `strategy_or_pace_comment`).
- **Prevents double counting:** skips `penalty_or_grid_drop` if the driver's `grid > quali_pos` (already reflected in the model) and skips `weather_warning` if `pre_race_rain_flag == 1`.
- **Hard cap:** total log-odds nudge per driver is clipped to `±0.10` (~±10% relative probability), then renormalized to `100%`.
- **Forward-test log:** live runs with `--log` record both `model_probability` and `win_probability` to `data/predictions_log.csv` so the news layer can be judged honestly on future races.
- Disable anytime with `--no-news` (`use_news=False`).

---

## Honest Report: Strengths, Limits & Next Steps

### Season-by-Season Breakdown (Grid Baseline vs. Ensemble)

| Season | Races | Baseline LL | Ensemble LL | Log-Loss Gain | Baseline Top-1 | Ensemble Top-1 | Ensemble Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 21 | 1.3299 | **1.2573** | +0.0726 | 38.1% | **47.6%** | 95.2% |
| 2020 | 17 | 1.6063 | **1.5326** | +0.0738 | 58.8% | 58.8% | 88.2% |
| 2021 | 22 | 1.7555 | **1.3791** | +0.3765 | 50.0% | 50.0% | 90.9% |
| 2022 | 22 | 1.8923 | **1.2323** | +0.6599 | **45.5%** | 31.8% | 95.5% |
| 2023 | 22 | 1.5594 | **0.5810** | +0.9783 | 63.6% | **86.4%** | 100.0% |
| 2024 | 24 | 1.7407 | **1.6569** | +0.0839 | **45.8%** | 41.7% | 87.5% |
| 2025 | 24 | 1.0883 | **0.9362** | +0.1521 | **66.7%** | 58.3% | 100.0% |
| 2026 | 22 | 1.3644 | **0.9093** | +0.4551 | 68.2% | **72.7%** | 95.5% |

### Where It Beats the Baseline — and Where It Does Not
- **Beats the baseline on probability quality in 8 out of 8 seasons** (overall `-0.3608` nats log loss and `-0.0746` Brier). Biggest wins occur when a dominant driver/car starts off pole (2022, 2023, 2026) and the grid-only baseline underestimates their comeback probability.
- **Modest or negative Top-1 accuracy delta in tight multi-team seasons** (e.g., 2022, 2024, 2025): in closely matched seasons, picking the single #1 favorite is noisy (~42–58% Top-1) even when the full probability distribution is significantly better calibrated (94.3% Top-3 overall).
- **Sample-size caveat:** 274 total races (174 held-out test races) is a small dataset. A single safety car or Lap 1 collision shifts a 22-race season's Top-1 accuracy by ±4.5% and log loss by ±0.05–0.15.
- **Not a betting tool:** Bookmaker markets incorporate live telemetry, long-run fuel-corrected tyre deg, and private team info not present in public APIs.

### 3 Ranked Next Steps
1. **Long-run race pace & tyre degradation from FP2 stints:** Extract fuel-adjusted race-simulation stint pace (lap-to-lap deg slope on Medium/Hard compounds) from OpenF1 laps rather than only single-lap best practice time.
2. **Monte Carlo race simulation (safety cars, pit strategy, Lap 1 incidents):** Combine driver pace distributions with circuit-specific safety-car rates and overtaking difficulty to simulate full race outcomes rather than predicting `won` directly.
3. **Bookmaker odds benchmark & forward news evaluation:** Log closing Saturday market odds alongside `data/predictions_log.csv` to measure the gap to sharp markets and evaluate over 30+ live races whether the capped RSS news layer improves out-of-sample log loss.

---

## Testing & Verification

Run the full automated test suite (20 tests covering table integrity, bit-for-bit leakage invariance across 44 features, probability validity across all models, news cap/double-counting/temporal filtering, and CLI/API behavior):

```bash
pytest -v
```

---

## Repository Structure

```
f1-win-probability-engine/
  .github/workflows/ci.yml   # GitHub Actions pytest CI
  data/
    raw/                     # Local disk caches (gitignored)
    processed/               # Cleaned parquet tables (gitignored)
  notebooks/
    01_explore_2023.ipynb    # Executed Phase 1 exploratory notebook
  reports/
    model_comparison.csv     # Walk-forward evaluation summary (2019-2026)
    figures/                 # Reliability diagrams / calibration plots
  src/
    config.py                # Paths, rate limits, Elo & news hyperparameters
    collect_jolpica.py       # Throttled, caching Jolpica-F1 collector
    collect_weather.py       # Open-Meteo archive, historical forecast & live forecast
    collect_fastf1.py        # OpenF1 keyless practice-pace collector
    collect_news.py          # 4-feed RSS collector with timestamp guard & dedupe
    news_signals.py          # Signal extraction, double-count guard, ±0.10 cap & log
    build_table.py           # Core race_driver table builder
    ratings.py               # Race-by-race pairwise driver & constructor Elo
    features.py              # 46 leak-free pre-race features
    models.py                # Baseline, LogReg, CondLogit, LightGBM, Calibration, Ensemble
    evaluate.py              # Walk-forward harness, ablation, calibration plots
    predict.py               # predict(race, date, use_news=True) + CLI
  tests/
    test_table_integrity.py  # Schema, uniqueness, 1 winner/race, positive grids
    test_leakage.py          # Outcome mutation & cutoff truncation invariance
    test_probabilities.py    # Non-negativity & sum-to-1 across all models
    test_news_layer.py       # Cap, double-counting guard, future filter, --no-news
    test_predict.py          # Backtest output contract & upcoming qualifying guard
```

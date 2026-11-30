# F1 Win-Probability Engine

Built using Python, scikit-learn, LightGBM, Jolpica-F1, Open-Meteo, and OpenF1.

A Saturday-evening Formula 1 win-probability engine I built to learn how to model rare competitive events honestly without data leakage. Given a Grand Prix and a prediction date (after qualifying, before the race), it outputs calibrated win probabilities for every driver on the grid summing to 100%, with an optional capped RSS news layer.

I wanted to get three things right: zero temporal leakage (no peeking at future races or race-day outcomes), proper probabilistic scoring (walk-forward log loss and calibration instead of just picking a winner), and an honest post-model news layer that cannot overwhelm the data.

Interactive simulator & walkthrough: https://laxexe.github.io/f1-win-probability-engine/  
Latest release & downloads: https://github.com/LaxExe/f1-win-probability-engine/releases/latest

## Download & run it

You need Python 3.10+ (macOS users also need `brew install libomp` for LightGBM).

### Option 1: Install from the latest GitHub Release

```bash
pip install https://github.com/LaxExe/f1-win-probability-engine/releases/download/v1.0.0/f1_win_probability_engine-1.0.0-py3-none-any.whl
```

### Option 2: Clone and run from source

```bash
git clone https://github.com/LaxExe/f1-win-probability-engine.git
cd f1-win-probability-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Fetch and cache the free datasets (no API keys required), then run a prediction:

```bash
python -m src.collect_jolpica              # 2014–2026 results, qualifying, schedules, circuits
python -m src.build_table                  # build data/processed/race_driver.parquet (274 races)
python -m src.collect_weather              # Open-Meteo weekend weather across all 274 races
python -m src.collect_fastf1 --seasons 2023 2024 2025 2026
python -m src.features                     # build 46 leak-free features + pairwise Elo

# Backtest a past race (news layer off by default for historical races)
python -m src.predict --race "Monaco Grand Prix" --date 2025-05-24 --no-news

# Live Saturday-evening prediction (fails loudly if qualifying hasn't happened yet)
python -m src.predict --race "Abu Dhabi Grand Prix" --date 2026-12-05 --log
```

Tests: `pytest -v` (20 tests covering table integrity, leakage invariance, probability validity, news caps, and the CLI).

## Problems and how they were addressed

| Problem | What happens | How it was addressed |
|---|---|---|
| **Temporal leakage** | Random train/test splits let the model train on Race 15 of 2024 and predict Race 4, leaking which car is dominant that year. | **Strict walk-forward validation** (train on seasons `< Y`, test on `Y`) plus an automated leakage test that mutates all outcomes on or after `race_date` and asserts bit-for-bit identical features across all 44 core+weather features. |
| **Independent binary probabilities** | Predicting `P(win)` per driver independently makes race totals sum to 40% or 180%, and ignores who else is on the grid. | **Race-level normalization & conditional logit.** Every model outputs relative scores floored at `1e-4` and normalized within each race so the field sums to exactly `1.0`. |
| **Regulation resets (2022, 2026)** | A team dominant under old rules looks artificially strong at the start of a new regulation era. | **Pairwise Elo with reset regression.** Ratings revert 15% toward 1500 between normal seasons and 45% on major regulation resets (2022, 2026), letting in-season form take over quickly. |
| **Small sample overfitting** | 13 seasons is 5,589 rows, but only 274 races (274 winner events). Deep trees and isotonic calibration overfit badly. | **Shallow regularized LightGBM** (`max_depth=3`, `num_leaves=7`, validation-season early stopping), **1-parameter temperature scaling** on held-out seasons, and a **LogReg + Calibrated LightGBM ensemble**. |
| **Untestable news & double counting** | There is no clean archive of Saturday-evening F1 news for 2014–2025, and grid penalties in news can be counted twice if already reflected in `grid`. | **Post-model capped RSS layer.** Kept outside the trained model, capped strictly at `±0.10` log-odds (~±10% relative probability), skips penalties already reflected in `grid > quali_pos`, and logs live runs to `data/predictions_log.csv` for forward testing. |

## How the pipeline works

1. **Collect & cache.** Pulls 2014–2026 race results, qualifying, schedules, and circuit coordinates from Jolpica-F1 (throttled with `Retry-After` backoff), weekend weather from Open-Meteo (Saturday archive + 2022+ historical forecasts + live forecasts), and 2023–2026 practice pace from keyless OpenF1 (since FastF1 3.10+ now prompts for F1 account credentials). Everything is cached to `data/raw/`.
2. **Build `race_driver`.** Merges results and qualifying into one row per `(season, round, driver_id)` (5,589 rows across 274 races). Remaps pit-lane starts (`grid == 0`) to `max_grid + 1` so 0 is never treated as better than pole.
3. **Engineer 46 leak-free features.** Grid/qualifying pace & gap to pole, teammate delta, exponentially recency-weighted 3/5-race driver and constructor form, mechanical DNF rate, pre-race standings, circuit history, race-by-race pairwise Elo, Saturday weather & historical wet-weather skill, and OpenF1 practice gap.
4. **Train, calibrate, ensemble.** Blends L2 Logistic Regression (44 core+weather features, already calibrated at 0.0064 ECE) with temperature-calibrated LightGBM (46 features, handling pre-2023 missing practice pace natively via `NaN` splits).
5. **Apply capped RSS news (live only).** Fetches BBC Sport F1, Autosport, Motorsport.com, and RaceFans via `feedparser`, filters strictly to `published_at <= prediction_time`, extracts structured signals, caps total nudge at `±0.10`, and renormalizes to 100%.

## Walk-forward results (2019–2026, 174 held-out races)

Primary metric is **winner log loss** (mean $-\ln p_{\text{winner}}$ across races; uniform 1/20 guessing = `2.9957`; lower is better).

| Model | Test Races | Winner Log Loss ↓ | Brier Score ↓ | Top-1 Acc ↑ | Top-3 Acc ↑ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Grid Baseline (lookup table) | 174 | 1.5385 | 0.6427 | 54.6% | 87.4% | 0.0044 |
| Logistic Regression (44 feat) | 174 | 1.2027 | 0.5829 | 54.0% | 93.1% | 0.0064 |
| Conditional Logit / Softmax (44 feat) | 174 | 1.2053 | 0.5797 | 54.6% | 90.8% | 0.0078 |
| LightGBM (calibrated, 46 feat) | 174 | 1.2012 | 0.5695 | 54.6% | 93.7% | 0.0107 |
| **Ensemble (LogReg + Calibrated LGBM)** | **174** | **1.1778** | **0.5681** | **55.7%** | **94.3%** | **0.0097** |

![Calibration Reliability Diagram](reports/figures/final_calibration.png)

### Honest report: where it wins, where it doesn't

- **Probability quality:** The ensemble beats the grid-position baseline in winner log loss in **all 8 held-out seasons (2019–2026)**, saving `-0.3608` nats overall and lifting Top-3 accuracy from `87.4%` to `94.3%`. Biggest gains happen when a dominant car starts off pole (2022, 2023, 2026).
- **Tight multi-team seasons:** In closely matched years (2022, 2024, 2025), Top-1 accuracy is slightly below the pole-sitter baseline even while log loss and Top-3 accuracy improve — one safety car or Lap 1 crash swings a 22-race season by ±4.5%.
- **Weather & practice ablation:** Open-Meteo weather + wet-weather skill improved all three models across 174 races (LightGBM `1.2187 → 1.1919`). OpenF1 practice pace helped LightGBM (`1.2082 → 1.1690` on 2024–2026) but slightly hurt linear Logistic Regression due to pre-2023 missingness, so it is kept for LightGBM only.
- **Not a betting tool:** 174 test races carry wide error bars, and bookmaker markets incorporate live telemetry and long-run fuel-corrected tyre deg not available in free APIs.

### Next steps

1. **FP2 long-run stint pace & tyre degradation** from OpenF1 laps instead of single-lap best practice time.
2. **Monte Carlo race simulation** incorporating circuit safety-car rates, pit-stop loss, and overtaking difficulty.
3. **Forward-test tracking** comparing closing market odds and news-adjusted vs. pure-model log loss over 30+ live races in `data/predictions_log.csv`.

## Python API & CLI

```python
from src.predict import predict

probs = predict("Monaco Grand Prix", "2025-05-24", use_news=False)
```

Returns `driver`, `constructor`, `grid`, `model_probability`, `news_adjustment`, and `win_probability` (sorted descending, summing to `1.0`).

## Tests

There are 20 tests across 5 files (`pytest -v`):

- `test_table_integrity.py` checks schema, uniqueness, exactly 1 winner per race, grid size bounds, and positive grid positions.
- `test_leakage.py` mutates all outcomes on or after a target race date (and truncates future races) and verifies bit-for-bit feature invariance across all 44 core+weather features.
- `test_probabilities.py` checks finiteness, non-negativity, and exact sum-to-1 per race across all 5 models.
- `test_news_layer.py` checks the `±0.10` cap, grid-penalty double-counting prevention, future-article exclusion, and exact `--no-news` parity.
- `test_predict.py` verifies the backtest output contract and confirms upcoming races without qualifying raise `QualifyingNotAvailableError`.

GitHub Actions runs `pytest -v` on every push and pull request.

## Project layout

```
src/
  config.py            paths, rate limits, Elo & news hyperparameters
  collect_jolpica.py   throttled, caching Jolpica-F1 client
  collect_weather.py   Open-Meteo archive, historical forecast & live forecast
  collect_fastf1.py    OpenF1 keyless practice-pace collector
  collect_news.py      4-feed RSS collector with timestamp guard & dedupe
  news_signals.py      signal extraction, double-count guard, ±0.10 cap & log
  build_table.py       merges results + qualifying into race_driver
  ratings.py           race-by-race pairwise driver & constructor Elo
  features.py          46 leak-free pre-race features
  models.py            baseline, LogReg, CondLogit, LightGBM, calibration, ensemble
  evaluate.py          walk-forward harness, ablation & calibration plots
  predict.py           predict(race, date, use_news=True) + CLI
tests/                 20 automated tests
notebooks/             executed 2023 exploration notebook
reports/               model_comparison.csv and calibration plots
docs/                  GitHub Pages interactive simulator & walkthrough
```

## License

MIT. See [LICENSE](LICENSE).

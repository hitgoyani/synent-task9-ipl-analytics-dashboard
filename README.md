# IPL Intelligence — Live Win Probability Predictor & Cricket Analytics

**B.Tech IT Major Summer Internship Project (Upgraded from Task 9) | Synent Technologies | Candidate ID: SYN/M2/IP1050**

---

## Project Objective & Problem Statement

IPL Intelligence is a reproducible machine learning and analytics application that estimates **live second-innings chase win probabilities** and provides **historical team and venue analytics** for Indian Premier League (IPL) matches.

In a T20 chase, the first-innings target is already fixed, making the second innings a self-contained resource-management problem (`runs_required`, `balls_remaining`, `wickets_remaining`, `required_run_rate`, and recent scoring/wicket momentum). Given a manually entered live second-innings scoreboard state, the system estimates:

$$P(\text{chasing team wins} \mid \text{observed scoreboard state},\; \text{decisive 20-over regulation chase})$$

> **Historical Task 9 Preservation:** `notebook/ipl_live_win_predictor.ipynb`, `Task9_Report.pdf`, `images/`, and `model/model_metrics.*` belong to the earlier Task 9 submission (`132,877` rows, 257 MiB Random Forest) and are preserved for reference and baseline replay (`python tools/replay_baseline.py`). The current production application runs on `app.py` + `ipl/` + `data/processed/` + `model/generations/`.

---

## Supported Prediction Scope & Implemented Features

### Page 1 — Live Win Predictor
- **Manual scoreboard input:** Enter match context (`Season`, `Venue`, `Batting team`, `Bowling team`, `Winning target`) and live state (`Completed overs`, `Legal balls in current over`, `Scoreboard runs`, `Wickets fallen`, and `Recent runs` / `Recent wickets` over the last 30 legal balls when `balls_completed > 30`). There is **no automatic live-score API**.
- **Scope guard & validation:** Explicitly excludes revised-target/allocation chases, Super Overs, penalty-run adjustments, unavailable batters (`absent hurt` / `retired hurt`), and miscounted overs; rejects inconsistent scoreboards (e.g., momentum exceeding scoreboard totals or unreachable zero-ball states) via `ipl/cricket.py`.
- **Deterministic terminal resolution:** Immediately resolves won (`runs >= target`), lost (`wickets == 10` or `balls == 120` with `runs < target - 1`), and tied (`runs == target - 1` at `wickets == 10` or `balls == 120`) states without calling the ML model.
- **Probability display & history:** Displays team-colored probability gauges, identifies the favored side (or equal probability when `50.0%` vs `50.0%`), clears stale predictions whenever inputs change, tracks up to 5 recent manual predictions per model generation, and provides a head-to-head match history expander.

### Page 2 — Team & Venue Analytics
- **Complete source archive coverage:** Reads `matches.csv` directly (all `1,243` archived matches across `19` seasons), independent of ML training exclusions.
- **Team analytics:** Played, Wins, Losses, Win Rate (`wins / (wins + losses)`), Ties, No Results, Chase Success Rate, Defend Success Rate, Highest Target Chased, Highest Winning Chase Score, Lowest Defended Score (all formats & full 20-over regulation), Mean First-Innings Score, Last 5 & Last 10 Form, Season Win Rate Chart, Opponent/Venue Breakdowns, and Filterable Match History.
- **Venue analytics:** Matches Played, Mean Target, Chase Success Rate, Matches per Season, Season Chase Win % Chart, and Venue Match History across `36` canonical grounds.

---

## System & Repository Architecture

### Committed Source & Reports vs Generated Artifacts

| Category | Paths | Notes |
|---|---|---|
| **Committed source & config** | `app.py`, `ipl/`, `tests/`, `tools/`, `requirements.txt`, `run_app.bat`, `.streamlit/config.toml`, `AGENTS.md`, `README.md` | Core application, cricket domain rules, tests, and launcher |
| **Committed docs & verified reports** | `docs/` (`AUDIT.md`, `DOMAIN_RULES.md`, `PROGRESS.md`), `reports/` (`baseline-task9.json`, `dataset-manifest.json`, `dataset-quality.json`, `benchmark.json`) | Engineering audit, domain rules, and exact benchmark/dataset manifests |
| **Committed historical Task 9 files** | `notebook/ipl_live_win_predictor.ipynb`, `notebook/regulation_chases.ipynb`, `Task9_Report.pdf`, `images/`, `model/model_metrics.*`, `model/*split.json` | Preserved original submission + lightweight exploration notebook |
| **Generated locally (gitignored)** | `data/raw/`, `data/processed/`, `model/generations/`, `model/current.json`, `data/baselines/` | Reconstructed cleanly via `python -m ipl.data` and `python -m ipl.train` |

### Module Layout (`Task9-IPLScorePredictor/`)

```
├── app.py                          # Streamlit entry point & dark UI CSS tokens
├── ipl/
│   ├── cricket.py                  # Shared ChaseState, Scorebook, event rules & feature contract (event-window-1)
│   ├── names.py                    # Conservative franchise aliases & ground registry loader
│   ├── grounds.json                # Cricsheet 1.3.0 venue-ID crosswalk (36 grounds)
│   ├── parser.py                   # Match reconstruction & strict ML eligibility checks
│   ├── data.py                     # Download, SHA-256 verification & atomic dataset builds
│   ├── analytics.py                # Descriptive team/venue statistics over all archived matches
│   ├── evaluation.py               # Chronological partitions, match-balanced metrics & bootstrap diagnostics
│   ├── train.py                    # CPU benchmark, calibration comparison & model bundle publisher
│   ├── inference.py                # Checksum/version-verified bundle loader & terminal state handler
│   ├── verify.py                   # Independent two-table audit of matches.csv and states.csv
│   └── dashboard.py                # Two-page Streamlit UI (Live Predictor + Team & Venue Analytics)
├── tests/                          # Automated unit & Streamlit AppTest suite + offline fixture ZIP
├── tools/replay_baseline.py        # Read-only replay of the historical Task 9 baseline
├── docs/                           # AUDIT.md, DOMAIN_RULES.md, PROGRESS.md
├── reports/                        # Dataset manifests, quality summary & full ML benchmark JSON
├── requirements.txt                # Pinned Python dependencies
└── run_app.bat                     # Windows launcher (.venv, VIRTUAL_ENV, and ..\.venv aware)
```

---

## Dataset Source, Preprocessing & Attribution

- **Source & License Attribution:** Official ball-by-ball IPL JSON data (`1.3.0`) from **[Cricsheet](https://cricsheet.org/downloads/ipl_json.zip)**, provided under the **Open Data Commons Attribution License (ODC-By)**.
- **Active archive SHA-256:** `46ff2f5e41147510a55502e52ea8761b216a319974cad907d6ff2d8c2d4be495`
- **Active dataset ID:** `a111ec5190fd85844337d8bcc7a42b94e44cf84f362356e181329f555816b13e` (`schema: ipl-regulation-v1`, `feature_version: event-window-1`)
- **Complete match accounting (`matches.csv` — 1,243 matches, 19 seasons, 15 teams, 36 grounds):**
  - Decided matches: **1,218** (`1,195` ordinary regulation decisions + `23` `D/L` decisions)
  - Regulation ties (Super Over / eliminator / bowl-out): **16**
  - No-result matches: **9**
- **ML modelling cohort (`states.csv` — 1,153 eligible matches, 134,218 live states):**
  - `eligible`: **1,153** matches (`628` chase wins / `70,409` states; `525` chase losses / `63,809` states)
  - Excluded (**90** matches): `special_method` (23), `retired_hurt_availability` (18), `tiebreak` (16), `revised_overs` (10), `no_result` (9), `miscounted_overs` (7), `absent_hurt` (6), `penalty_runs` (1).
- **Leakage & integrity controls:** Only pre-delivery live states (`event_id = 0` at `0/0` through the state immediately preceding the final event) are emitted; terminal balls (`runs >= target`, `wickets == 10`, or `balls == 120`) are never passed to training. Wides and no-balls update scoreboard runs/wickets and 30-ball rolling windows without advancing legal balls. Content-addressed SHA-256 manifests prevent stale caches.

---

## Feature Engineering (`event-window-1`)

A single shared contract in `ipl/cricket.py` computes identical features during dataset generation and live inference:
- **Full contract (14 features):** `batting_team`, `bowling_team`, `venue`, `target`, `current_runs`, `current_wickets`, `wickets_remaining`, `balls_completed`, `balls_remaining`, `runs_required`, `current_run_rate`, `required_run_rate`, `recent_runs`, `recent_wickets`.
- **Selected model subset (`CORE`, 7 numeric features):** `target`, `runs_required`, `wickets_remaining`, `balls_remaining`, `required_run_rate`, `recent_runs`, `recent_wickets`.

---

## Machine Learning Methodology & Evaluation

### Chronological Match-Level Partitions (Zero Match Overlap)

| Partition | Date Range | Matches | Live States | Chase Win Rate | Role |
|---|---|---|---|---|---|
| `train` | 2008-04-18 to 2019-05-12 | 692 | 80,577 | 54.9% (380/692) | Candidate model & hyperparameter fitting |
| `tune` | 2020-09-19 to 2021-10-15 | 114 | 13,242 | 57.9% (66/114) | Hyperparameter & feature-set tuning |
| `calibrate` | 2022-03-26 to 2022-05-29 | 73 | 8,575 | 49.3% (36/73) | Sigmoid & isotonic calibration fitting |
| `select` | 2023-03-31 to 2024-05-26 | 139 | 16,281 | 48.9% (68/139) | Champion model & calibration selection |
| `test` | 2025-03-22 to 2026-05-31 | 135 | 15,543 | 57.8% (78/135) | Held-out historical backtest |

### Candidate Comparison & Selection Reasoning
- **Evaluated families:** `DummyClassifier` (`constant` prior baseline), `LogisticRegression` (`logistic`), `RandomForestClassifier` (`forest`), and `HistGradientBoostingClassifier` (`boost`), each compared across `raw`, `sigmoid`, and `isotonic` calibration on `select` (2023–2024).
- **Metric priority:** Match-balanced **Brier Score** (probability mean squared error), then **Log Loss** (cross-entropy), then serialized artifact size (`bytes`). ROC-AUC measures ranking discrimination, while Brier Score and Log Loss directly measure probability accuracy and calibration quality.
- **Selected champion:** `LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42)` using the **7-feature `CORE` subset** and **`raw` (uncalibrated)** outputs (`1,973` bytes, `3.67 ms` median CPU inference).
  - Dropping team/venue one-hot features outperformed full-feature models on out-of-time validation (`select` Brier `0.1419` vs `0.1440` for Random Forest and `0.1567` for HistGradientBoosting) because franchise transitions and expansion teams/venues generalize poorly via static one-hot encoding.
  - `raw` logistic outputs beat `sigmoid` (`0.1427`) and `isotonic` (`0.1435`) on `select` Brier Score and avoided overfitting the small 73-match 2022 calibration window.

### Verified Metrics ([reports/benchmark.json](reports/benchmark.json))

| Evaluation Scope | Brier Score | Log Loss | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Validation (`select`, 2023–2024, match-balanced) | 0.1419 | 0.4340 | 0.8841 | 79.62% | 0.8343 | 0.7281 | 0.7776 |
| Backtest (`test`, 2025–2026, match-balanced) | **0.1333** | **0.4066** | **0.9105** | **80.16%** | 0.8977 | 0.7411 | 0.8119 |
| Backtest (`test`, 2025–2026, state-weighted) | 0.1366 | 0.4155 | 0.9062 | 79.56% | 0.8888 | 0.7237 | 0.7978 |
| Constant Prior Baseline (`test`, match-balanced) | 0.2459 | 0.6849 | 0.5000 | 57.78% | 0.5778 | 1.0000 | 0.7324 |

- **95% Match-Cluster Bootstrap (`test`, 1,000 resamples):** Brier `[0.1079, 0.1571]`, Brier gain over constant baseline `[0.0857, 0.1405]`, Log Loss `[0.3405, 0.4706]`.

---

## Installation & Usage (Windows)

All commands below assume your working directory is `Task9-IPLScorePredictor/`.

### Option A — Fresh Clone (Project-Local Virtual Environment, Recommended for Portability)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then reconstruct the dataset and train the model locally:

```powershell
.\.venv\Scripts\python.exe -m ipl.data download
.\.venv\Scripts\python.exe -m ipl.data build
.\.venv\Scripts\python.exe -m ipl.verify
.\.venv\Scripts\python.exe -m ipl.train
```

Launch the app:

```powershell
.\run_app.bat
```
(Or `.\.venv\Scripts\python.exe -m streamlit run app.py`.)

### Option B — Existing Internship Workspace (`..\.venv`)

`run_app.bat` automatically detects `.venv\Scripts\python.exe` first, then active `%VIRTUAL_ENV%`, then `..\.venv\Scripts\python.exe`. From `Task9-IPLScorePredictor/`:

```powershell
# Launch application (uses ..\.venv automatically if no local .venv exists)
.\run_app.bat

# Or launch directly via CLI
..\.venv\Scripts\python.exe -m streamlit run app.py

# Run automated tests & independent dataset audit
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
..\.venv\Scripts\python.exe -m ipl.verify
..\.venv\Scripts\python.exe tools/replay_baseline.py

# Rebuild dataset or retrain model (only if source data or code changes)
..\.venv\Scripts\python.exe -m ipl.data build
..\.venv\Scripts\python.exe -m ipl.train
```

---

## Known Limitations

- **Manual scoreboard entry only:** No live cricket score API is connected.
- **Conditional outcome scope:** Estimates `P(chase win | state, decisive 20-over regulation chase)`; does not predict tie or rain-interruption probabilities.
- **Context-independent predictor:** The active `CORE` Logistic Regression model does not use team or venue features; team/venue inputs label gauges and filter head-to-head history without altering numerical probabilities.
- **Historical backtest vs prospective test:** The `2025–2026` partition is a held-out historical backtest on data available at build time, not an unseen prospective test on future seasons.
- **Era base-rate shift & mid-bin calibration:** Chasing teams won `55.3%` in `train+tune` (`2008–2021`), `48.9%` in `select` (`2023–2024`), and `57.8%` in `test` (`2025–2026`). In `2025–2026` reliability bins, observed win rates exceed raw forecasts in middle bins (e.g., bin `[0.3, 0.4]` forecasts `0.350` vs observed `0.624`).
- **Outcome-conditioned match filtering & source gaps:** Training excludes matches ending in ties, `D/L`, hurt retirements, or interruptions (known post-match). Some unplayed washouts (e.g., 25 April 2017 RCB vs SRH) are absent from Cricsheet.

---

## Author

**Hit Goyani** · B.Tech Information Technology · Synent Technologies Data Science Internship (`SYN/M2/IP1050`)

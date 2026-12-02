# Engineering Progress & Handover Log

**Project Status: Feature-Frozen / Finalized for Internship Submission**

## 1. Historical Task 9 Baseline (`2f10be6`)

- Preserved byte-for-byte in `data/baselines/task9-2f10be6` and indexed in `reports/baseline-task9.json`.
- Reproducible via read-only `python tools/replay_baseline.py`:
  - `132,877` cached rows (`1,195` matches), `533` terminal innings states, `15,758` early-innings recent-run disagreements.
  - Saved 257 MiB (`269,596,875` bytes) Random Forest test scores on `15,249` rows: Accuracy `0.7867`, ROC-AUC `0.8933`, Brier `0.1460`.
- Audit findings `A01`–`A12` are documented in `docs/AUDIT.md` and domain definitions in `docs/DOMAIN_RULES.md`.

## 2. Upgraded Regulation-Chase System (`ipl/`)

- **Domain & Parser (`ipl/cricket.py`, `ipl/parser.py`, `ipl/names.py`, `ipl/grounds.json`):**
  - Separated complete archived history (`matches.csv`: `1,243` matches) from strict ML chase states (`states.csv`: `1,153` eligible matches, `134,218` live states).
  - Reconciled all `1,243` matches: `1,195` ordinary decisions + `23` `D/L` decisions (`1,218` decided), `16` regulation ties, `9` no-results; `90` ML exclusions (`23` special_method, `18` retired_hurt_availability, `16` tiebreak, `10` revised_overs, `9` no_result, `7` miscounted_overs, `6` absent_hurt, `1` penalty_runs).
  - Enforced a single `event-window-1` feature contract across training and manual inference, including `0/0` opening states and illegal-delivery momentum tracking.
  - Mapped 36 grounds using Cricsheet 1.3.0 registry IDs (`ipl/grounds.json`).
- **Deterministic Data & Independent Verifier (`ipl/data.py`, `ipl/verify.py`):**
  - Content-addressed raw and processed generations with SHA-256 verification and atomic publication.
  - Source-only rebuild from raw archive (`46ff2f5e...zip`) deterministically reproduces `dataset_id = a111ec5190fd85844337d8bcc7a42b94e44cf84f362356e181329f555816b13e` in ~3 seconds.
  - `python -m ipl.verify` independently checks every row and rolling window across both tables.
- **CPU Benchmark & Model Selection (`ipl/evaluation.py`, `ipl/train.py`, `ipl/inference.py`):**
  - Evaluated `constant`, `logistic`, `forest`, and `boost` across chronological partitions (`train` 2008–2019, `tune` 2020–2021, `calibrate` 2022, `select` 2023–2024, `test` 2025–2026).
  - Selected `LogisticRegression` (`CORE` 7 numeric features, `raw` uncalibrated, `1,973` bytes, `3.67 ms` median single-row inference) on `select` match-balanced Brier (`0.1419`), log loss (`0.4340`), and ROC-AUC (`0.8841`).
  - Backtest (`test`, 2025–2026, match-balanced): Brier `0.1333`, Log Loss `0.4066`, ROC-AUC `0.9105`, Accuracy `80.16%`.
- **Application, Launcher & Finalization (`app.py`, `ipl/dashboard.py`, `run_app.bat`, `tests/`):**
  - Lazy model loading so analytics work without a trained model; stale-prediction guard via widget state keys; explicit handling of terminal states and out-of-scope innings; model-scope caption under prediction outputs clarifying that team/venue inputs label the matchup without altering the 7-feature logistic forecast.
  - Added `TypeError` resilience in manifest loading, hardened `run_app.bat` (`VIRTUAL_ENV` existence check, `%*` forwarding, CRLF line endings), added `.ruff_cache/` to `.gitignore`, documented feature freeze in `AGENTS.md`, and updated `README.md` with project-local `.venv` fresh-clone setup and Cricsheet ODC-By attribution.
  - Expanded regression tests in `tests/test_application.py`.

## 3. Final Verification Status

- Unit suite (`python -m unittest discover -s tests -v`): passed (`20` tests).
- Independent table audit (`python -m ipl.verify`): passed (`1,243` source matches, `1,153` eligible matches, `134,218` live states).
- Linter (`ruff check ipl tests tools app.py`): passed (`All checks passed!`).
- Baseline replay (`python tools/replay_baseline.py`): passed.
- Source-only dataset reproduction: passed (exact `dataset_id` and output SHA-256 match).
- Streamlit HTTP server (`run_app.bat` -> `/_stcore/health` `200 ok`) and real-artifact `AppTest`: passed.
- Interactive Chrome DevTools browser session: not run (Chrome remote debugging `DevToolsActivePort` unavailable in local environment).

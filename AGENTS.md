# Working on IPL Intelligence

**Project Status: Feature-Frozen (Maintenance Mode).**  
This project has completed its final internship milestone. Do not add new modelling pipelines, major features, live APIs, databases, or architectural rewrites. Only fix confirmed bugs, refresh Cricsheet data if needed, or maintain documentation and tests.

This repository contains a historical Task 9 submission and a versioned regulation-chase application. Start with [README.md](README.md) and [docs/PROGRESS.md](docs/PROGRESS.md). The original notebook, report, screenshots and model metrics describe the earlier submission.

- Use the current Python modules for CLI, Streamlit and notebook changes. Keep one feature contract in `ipl/cricket.py`.
- Preserve raw archives, manifests, existing user edits and historical outputs. Build and train into new generations. Never patch the internals of a deserialized estimator.
- Add an offline fixture for rule or eligibility changes. Run the unit suite and the full two-table verifier after changing the parser. Inspect exclusion counts and individual affected matches.
- Use complete matches in chronological partitions. Keep the published 2025–26 backtest out of selection decisions. Label any future evaluation with its data cutoff and model provenance.
- Read `docs/DOMAIN_RULES.md` before broadening support. Keep all source matches available to descriptive analytics, including ties, special methods and no-results.

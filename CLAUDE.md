# CLAUDE.md: trial-termination-risk
Standard: Research Project Standard v2

## What this is
Predicting early termination of industry-sponsored Phase 2/3 trials from information available at registration, using public ClinicalTrials.gov data (AACT plus record history), with LLM-extracted eligibility features and a validated taxonomy of termination reasons.

## Working rules
- Comments and docstrings say what each piece of code does and why it exists, not just the mechanics.
- Work is exploratory. Instruments (cohort rule, split, features, metrics, taxonomy, prompts, schemas) can change freely; log each change in docs/changelog.md with its reason. The held-out split stays unexamined during development. Freeze only before a confirmatory run (docs/frozen_config.md).
- Tests for deterministic logic, against fixtures in tests/fixtures/.

## Repo conventions
- Data stays out of git. The README records data sources with URLs, versions, access dates and licenses.
- Secrets in .env; .env.example lists key names only.
- Data lives in DATA_DIR (set in .env, fallback ./data). Never hard-code data paths.
- Never commit bulk registry text (eligibility criteria, "why stopped") or data tables. Aggregate counts in docs are fine.
- This repo is public. Make no result claims in the README until a confirmatory run; mark everything else exploratory.
- Small fixes (typos, wording, links, one-line config) go straight to main. Anything that changes behavior, an instrument or a version goes on a branch with a PR.

## Environment
Git Bash on Windows, uv, Python 3.11 (confirm key deps support it before changing). Key deps: duckdb (reads the AACT pipe-delimited snapshot), pandas, pyyaml, python-dotenv, requests; pytest and ipykernel for development. No GPU packages yet.

## Project-specific
- One pinned AACT snapshot for the whole project; its date is in README.md and configs/.
- Cohort window and temporal split are keyed on first-submitted (registration) date, never start date. The split lives in configs/split_v*.json.
- The held-out band is untouched until the confirmatory run. Status counts by year are the only thing computed on it before then.
- Every RQ1 feature carries a source: as-registered version or latest record. Latest-record features appear only in the leakage-gap comparison.
- Sponsor-history features use only trials registered before the current one.
- Termination reasons ("why stopped") are analysis output only, never predictive features.
- No exclusions based on actual end dates (outcome-dependent). COVID-era handling is set in configs and docs/methodology.md.
- No third-party record-history datasets with commercial-licensing terms.

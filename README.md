# trial-termination-risk

Predicting early termination of industry-sponsored Phase 2/3 clinical trials from information available at registration, using public ClinicalTrials.gov data.

Portfolio project on public registry data. Work in progress: everything below is exploratory, and there are no results yet.

## Question

For industry-sponsored interventional Phase 2 and 3 trials, how well can early termination be predicted from information available at registration, under a temporal held-out split, and how much better do the same models look when given the latest record instead (the leakage gap)? Secondary questions (proposed): whether LLM-extracted eligibility-criteria features are accurate enough to trust and add value, and what reasons trials give when they stop. Termination reasons are analysis output only, never predictive features.

## Data sources

Data is kept out of git. Code reads it from `DATA_DIR`, set in `.env` (see `.env.example`); `configs/data_sources.yaml` holds the full record.

| Source | URL | Version | Access date | Terms |
|---|---|---|---|---|
| AACT flat-file snapshot (CTTI) | https://aact.ctti-clinicaltrials.org | Monthly archive of 2026-11-01 (`20261101_export_ctgov.zip`, 49 tables, SHA-256 in `configs/data_sources.yaml`) | 2026-11-25 | Free for academic, commercial and independent research, with citation ([CTTI citation policy](https://ctti-clinicaltrials.org/citation-policy/)) |
| AACT monthly archives, 2017-2020 (CTTI) | https://aact.ctti-clinicaltrials.org | all 48 archives listed in `configs/archives.yaml`, 2017-01-05 to 2020-12-01, each with its size and SHA-256 there | 2026-11-28 to 2026-11-29 | as for AACT above |
| ClinicalTrials.gov API v2 (U.S. National Library of Medicine) | https://clinicaltrials.gov/api/v2 | 2.0.5 | 2026-11-25 | Pending confirmation |
| ClinicalTrials.gov record history | https://clinicaltrials.gov | not used: the history endpoints refuse scripted clients (see `docs/data_audit.md`) | 2026-11-27 | Pending confirmation |

AACT citation, as the CTTI citation policy asks:

> Aggregate Analysis of ClinicalTrials.gov (AACT) Database. Clinical Trials Transformation Initiative (CTTI). Available at: https://aact.ctti-clinicaltrials.org/ (Accessed: 2026-11-25). Version used: monthly archive of 2026-11-01.

The ClinicalTrials.gov terms are still to be confirmed.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 is installed by uv if missing.

```bash
git clone https://github.com/kaitlinmoore/trial-termination-risk.git
cd trial-termination-risk
uv sync
cp .env.example .env    # then set DATA_DIR to a folder outside the repo
uv run pytest
```

Download the AACT flat-file archive (free account) from the AACT downloads page, and extract it to `DATA_DIR/aact/20261101/` beside the zip.

## How to run

```bash
# Data audit: aggregate tables into docs/data_audit_tables.md, cohort ids into DATA_DIR/derived/
uv run python -m trial_termination_risk.audit.run_audit --snapshot 2026-11-01

# Cohort table: one row per cohort trial (registered 2008-2019) with role, labels and
# RQ1 eligibility, checked against the schema contract, written to
# DATA_DIR/derived/cohort_table_v1_20261101.parquet. Prints counts by role and status.
uv run python -m trial_termination_risk.data.cohort_table
```

Archive view (exploratory). Match the 2017-2019 trials to AACT monthly archives, check the archives against the pinned snapshot and the mapping, extract the matched trials' rows, assemble the archive view and measure field drift on 2019 registrations. Each archive zip sits, as downloaded, in `DATA_DIR/archives/<YYYYMMDD>/`; it is only read, and only the needed tables are unpacked, to a temporary folder that is removed afterwards.

```bash
# configs/archives.yaml (sizes, checksums), docs/archive_matching.md,
# DATA_DIR/derived/archive_match_v1.parquet, archive_match_v2.parquet (delayed-posting flag)
# and archive_match_v3.parquet (first archive after posting that holds the record; reads
# each archive's nct_ids once and caches them in DATA_DIR/archives/<YYYYMMDD>/record_index/)
uv run python -m trial_termination_risk.archives.catalog
# docs/archive_compatibility.md: one archive against the pinned snapshot
uv run python -m trial_termination_risk.archives.compat --archive 2017-02-18
# docs/archive_vocabulary.md: values the mapping does not cover, across every needed archive,
# and every spelling of fields extracted without a legacy map (outcome type)
uv run python -m trial_termination_risk.archives.vocab
# docs/archive_membership.md: is a record posted on an archive's own date in it?
uv run python -m trial_termination_risk.archives.membership --archive 2018-02-01
# DATA_DIR/archives/<YYYYMMDD>/extracted/ for every needed archive, docs/archive_extraction.md.
# Follows the match named in configs/archive_view_v3.yaml. Incremental: archives already
# extracted with the current mapping, trial set and tables are skipped (--force redoes them).
uv run python -m trial_termination_risk.archives.extract --all
# DATA_DIR/derived/archive_view_v3/ (one parquet per table, plus coverage), docs/archive_view.md
uv run python -m trial_termination_risk.archives.view
# docs/drift_2019.md: archive view against the latest record, drift_dev (2019 registrations) only
uv run python -m trial_termination_risk.archives.drift
# docs/cohort_filter_drift.md: cohort-filter drift in both directions on 2019 registrations
uv run python -m trial_termination_risk.archives.cohort_drift
```

Features (exploratory). Build the RQ1 feature tables from the latest record (every cohort trial) and from the archive view (held-out and drift_dev), plus the held-out sensitivity flags. Needs the cohort table and archive view v3. The dictionary in `configs/features_v2.yaml` lists every column with its source rule, missing-value rule and feature-set membership (four sets: `full`, `honest`, `honest_plus_collaborators`, `honest_plus_ta`); the contract in `src/trial_termination_risk/features/schema.py` is checked before anything is written.

```bash
# docs/features.md, generated from configs/features_v2.yaml
uv run python -m trial_termination_risk.features.dictionary
# DATA_DIR/derived/features_latest_v2.parquet, features_archive_v2.parquet,
# heldout_flags_v2.parquet and sponsor_keys_v2.parquet (v1 files are left as they are).
# Prints row and flag coverage counts.
uv run python -m trial_termination_risk.features.build
# docs/feature_checks.md: missing values, view differences, outcome counts, criteria-count
# agreement, sponsor normalization and history (train, validation and drift_dev only)
uv run python -m trial_termination_risk.features.checks
```

Models (exploratory). Train the RQ1 models on the train band, select on the validation band, then rehearse the three held-out conditions on resolved 2019 registrations. XGBoost is selected for every feature set; LightGBM, logistic regression and the base rate are reference results. Needs the cohort table and the v2 feature tables. No held-out label is loaded: the loader refuses the held-out role outside a confirmatory run.

```bash
# XGBoost (selected) and LightGBM, logistic regression and the base rate (reference) for
# every feature set, seed refits, the library check, the leakage-gap decomposition refits
# and the honest-set comparison; runs saved under DATA_DIR/models/<run_id>/; selection
# written to configs/models_v2.yaml and validation results to docs/model_dev_results.md
uv run python -m trial_termination_risk.models.train
# Commit configs/models_v2.yaml first: the preview refuses to run on an uncommitted selection.
# docs/model_dev_preview.md: the three conditions on resolved drift_dev trials with both
# libraries, paired gaps, and the decomposition models' leakage gaps
uv run python -m trial_termination_risk.models.preview
```

The cohort rule, labels and split are approved and described in [docs/methodology.md](docs/methodology.md). The table's columns and invariants are defined in `src/trial_termination_risk/data/schema.py`; nothing is written if the table breaks them. Tests that need the built table are skipped when it is absent.

## Results

None yet.

## Methodology

See [docs/methodology.md](docs/methodology.md), the [data audit](docs/data_audit.md) and the [changelog](docs/changelog.md).

## Limitations and scope

Public registry data only. AACT holds the latest version of each record. For 2017-2019 registrations, an early copy comes from AACT's monthly archives: a median of 29 days after registration (first submitted) for held-out trials (p90 57) and 22 days for 2019 registrations (p90 40). That span includes the registry's review between submission and first posting (median 6 days, p90 24, across the cohort), whose edits are not public either. The near-registration condition therefore scores this early copy, not the record as submitted, and edits made before the copy are already in it. From first posting to the archive copy the median is about two weeks (16-17 days). Earlier registrations have no registration-time copy. Recent registrations are censored. See the [data audit](docs/data_audit.md), [archive matching](docs/archive_matching.md) and the limitations in [docs/methodology.md](docs/methodology.md).

## AI assistance

Code, documentation and the data audit were written with AI assistance (Claude). Deterministic logic is covered by tests on synthetic fixtures. Audit figures are produced by the committed code from the pinned snapshot.

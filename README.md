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
| AACT monthly archives, 2017-2020 (CTTI) | https://aact.ctti-clinicaltrials.org | the archives listed in `configs/archives.yaml` (downloaded ones carry a SHA-256 there) | 2026-11-28 (2017-02-18 archive) | as for AACT above |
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

Archive view (exploratory). Match the 2017-2019 trials to AACT monthly archives, check an archive against the pinned snapshot, and extract the matched trials' rows from a downloaded archive (zip extracted in `DATA_DIR/archives/<YYYYMMDD>/`):

```bash
# configs/archives.yaml, docs/archive_matching.md, DATA_DIR/derived/archive_match_v1.parquet
uv run python -m trial_termination_risk.archives.catalog
# docs/archive_compatibility.md
uv run python -m trial_termination_risk.archives.compat --archive 2017-02-18
# DATA_DIR/archives/20170218/extracted/
uv run python -m trial_termination_risk.archives.extract --archive 2017-02-18
```

The cohort rule, labels and split are approved and described in [docs/methodology.md](docs/methodology.md). The table's columns and invariants are defined in `src/trial_termination_risk/data/schema.py`; nothing is written if the table breaks them. Tests that need the built table are skipped when it is absent.

## Results

None yet.

## Methodology

See [docs/methodology.md](docs/methodology.md), the [data audit](docs/data_audit.md) and the [changelog](docs/changelog.md).

## Limitations and scope

Public registry data only. AACT holds the latest version of each record. For 2017-2019 registrations, an early copy comes from AACT's monthly archives, a median of about two weeks after first posting, so edits made in that window are already in it. Earlier registrations have no registration-time copy. Recent registrations are censored. See the data audit.

## AI assistance

Code, documentation and the data audit were written with AI assistance (Claude). Deterministic logic is covered by tests on synthetic fixtures. Audit figures are produced by the committed code from the pinned snapshot.

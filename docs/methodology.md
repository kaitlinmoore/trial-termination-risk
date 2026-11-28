# Methodology

Stub. Everything here is exploratory and proposed until the decisions it lists are settled. Instrument changes are logged in [changelog.md](changelog.md); the audit behind these choices is in [data_audit.md](data_audit.md).

## Data

### Sources

- **AACT** (Clinical Trials Transformation Initiative), flat-file snapshot: the permanent monthly archive of 2026-11-01 (`20261101_export_ctgov.zip`, 49 pipe-delimited tables), read in place with DuckDB. One snapshot for the whole project; version, checksum and access date are in `configs/data_sources.yaml`.
- **ClinicalTrials.gov record history**: needed for as-registered values. No source adopted yet; the routes checked are described in the audit (H6).

AACT holds only the latest version of each record. Every field taken from it is a latest-record value unless a history source says otherwise, and each feature will carry its source (as-registered or latest record).

### Cohort (`configs/cohort_v1.yaml`, proposed)

Interventional; phase `PHASE2`, `PHASE2/PHASE3` or `PHASE3`; lead sponsor class `INDUSTRY`; registered (`study_first_submitted_date`) on or after 2008-01-01. Proposed upper bound: registered before 2019-01-01. Phase, study type and sponsor class are filtered on their latest-record values.

### Labels (proposed)

- Positive: overall status terminated. Negative: completed.
- Withdrawn trials are excluded from RQ1 and kept for the termination-reason work.
- Suspended and unknown-status trials are reported separately and excluded pending a decision.
- Termination reasons (`why_stopped`) are analysis output only, never predictive features.

### Censoring

Recent registrations are mostly unresolved, and the ones that have resolved are disproportionately terminated. The window's upper bound is set where the resolved share is still high (at least 0.83 in every year through 2018). Restricting to resolved trials still selects on outcome timing; results apply to trials that reached a final status by the snapshot date.

### COVID-19

No exclusion on actual end dates, because they are outcome-dependent. Exposure is measured per year from the latest record. As-registered planned completion needs record history. Handling is an open decision.

### Temporal split (`configs/split_v1.json`, proposed)

Contiguous bands by registration year, keyed on `study_first_submitted_date`, never start date: train 2008-2014, validation 2015-2016, held-out 2017-2018. Trials outside the bands get none. Before the confirmatory run, only status counts by year and metadata measures are computed on the held-out band.

## Features, models, evaluation

Not started.

## Limitations

To be written with the results. Known so far: latest-record fields, censoring of recent registrations, the selection effect of using resolved trials only, and the missing record history.

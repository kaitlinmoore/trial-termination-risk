# Methodology

Work in progress. The cohort, labels and split below are approved; everything downstream of them is exploratory. Instrument changes are logged in [changelog.md](changelog.md); the audit behind these choices is in [data_audit.md](data_audit.md).

## Data

### Sources

- **AACT** (Clinical Trials Transformation Initiative), flat-file snapshot: the permanent monthly archive of 2026-11-01 (`20261101_export_ctgov.zip`, 49 pipe-delimited tables), read in place with DuckDB. One snapshot for the whole project; version, checksum and access date are in `configs/data_sources.yaml`.
- **ClinicalTrials.gov record history**: needed for as-registered values. No source adopted yet; the routes checked are described in the audit (H6).

AACT holds only the latest version of each record. Every field taken from it is a latest-record value unless a history source says otherwise, and each feature will carry its source (as-registered or latest record).

### Cohort (`configs/cohort_v1.yaml`, approved)

Interventional; phase `PHASE2`, `PHASE2/PHASE3` or `PHASE3`; lead sponsor class `INDUSTRY`; registered (`study_first_submitted_date`) on or after 2008-01-01 and before 2019-01-01. The window is keyed on registration date, never start date, because registration date is fixed on day one and start date can be revised or missing.

Phase, study type and sponsor class are filtered on their latest-record values. How often they change after registration will be measured on 2019 registrations against the monthly-archive copy of each record; if the drift is material, the filter is revisited.

### Labels (approved)

Labels come from `overall_status` in the pinned snapshot, after canonicalization (so `Unknown status` and `UNKNOWN` are the same value).

| Status | RQ1 label | Exclusion reason |
|---|---|---|
| `TERMINATED` | 1 | |
| `COMPLETED` | 0 | |
| `WITHDRAWN` | none | withdrawn |
| `SUSPENDED` | none | suspended |
| `UNKNOWN` | none | unknown |
| `NOT_YET_RECRUITING`, `RECRUITING`, `ENROLLING_BY_INVITATION`, `ACTIVE_NOT_RECRUITING` | none | open |

- Withdrawn trials are excluded from RQ1 and kept in the cohort table for the termination-reason work.
- Suspended, unknown-status and open trials are excluded from RQ1, with counts reported by year.
- **Sensitivity label:** the same rule with unknown status counted as terminated. Unknown status marks an open trial whose record has not been verified for two years, so most of these outcomes will never be recorded; counting them all as terminated bounds how much the exclusion can matter.
- A status outside this table stops the build. A new AACT status value needs a decision, not a default.
- Termination reasons (`why_stopped`) are analysis output only, never predictive features.

### Roles and the temporal split (`configs/split_v1.json`, approved)

Every trial in the cohort table has one role, assigned by registration year:

| Role | Registration years | Use |
|---|---|---|
| `train` | 2008-2014 | model fitting |
| `validation` | 2015-2016 | model selection, calibration, tier cut points |
| `heldout` | 2017-2018 | the confirmatory run only |
| `drift_dev` | 2019 | drift measurement and pipeline development; not a modeling band |

The three modeling bands cover the RQ1 window exactly. 2019 registrations pass the same filters but sit outside the window: they give drift measurement and pipeline development real, recent trials to work on, so that work never needs the held-out band. They are never trained on, selected on or scored as a modeling band, even when they have a label.

**Held-out rule.** Until the confirmatory run, held-out trials appear only in status counts, metadata measures and feature construction. No label-dependent analysis and no model scores are computed on them. The cohort-table build prints counts by role and status and nothing else about labels.

### Cohort table

`trial_termination_risk.data.cohort_table` builds one row per cohort trial registered 2008-2019 from the pinned snapshot and writes it to `DATA_DIR/derived/cohort_table_v1_20261101.parquet`. Every later step reads this table. Its columns, dtypes, allowed values and invariants are a committed contract (`trial_termination_risk.data.schema`, tested in `tests/contract/`):

- `nct_id` is unique;
- `label`, the sensitivity label and `exclusion_reason` agree with `overall_status` under the label rule;
- `registration_year` and `role` agree with the registration date and the split;
- `rq1_eligible` is true exactly when the role is a modeling band and the label is not null;
- the snapshot date, cohort version and split version are constant.

The build refuses to write a table that breaks the contract. Records posted before they were submitted are counted and reported rather than treated as errors; the 2026-11-01 snapshot has none.

Counts from the 2026-11-01 snapshot (status counts only):

| Role | Trials | RQ1-eligible (completed or terminated) |
|---|---|---|
| train | 15,512 | 14,497 |
| validation | 3,726 | 3,283 |
| heldout | 3,559 | 3,053 |
| drift_dev | 1,812 | not eligible |

### Censoring and selection bias

Recent registrations are mostly unresolved, and the ones that have resolved are disproportionately terminated. The window's upper bound is set where the resolved share is still high:

| Registration year | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Resolved share | 0.955 | 0.939 | 0.939 | 0.931 | 0.930 | 0.916 | 0.919 | 0.891 | 0.871 | 0.884 | 0.835 | 0.784 |

Resolved = completed or terminated, as a share of all cohort trials registered that year ([data_audit.md](data_audit.md), H2).

RQ1 uses only resolved trials. That drops trials still open at the snapshot (long trials, more of them registered late), unknown-status trials and withdrawn trials. Short trials are therefore over-represented, and because early termination is one of the quickest ways to resolve, terminations are over-represented most among recent registrations. The tilt grows with registration year and is largest in the held-out band. Every RQ1 estimate applies to trials that reached a final status by the snapshot date, not to all registered trials. The upper bound limits this bias; it does not remove it.

### COVID-19

No exclusion on actual end dates, because they are outcome-dependent; all trials are kept. Held-out results will be reported overall and stratified by COVID exposure.

**Exposure definition:** a trial is exposed when the interval from its as-registered planned start date to its as-registered planned primary completion date overlaps 2020-03-01 to 2021-12-31. The planned dates come from the archive view (the first AACT monthly archive after the trial's first posting), not the latest record, because the latest record holds actual dates written after the outcome was known. The definition is set here; it is implemented with the evaluation step. Latest-record exposure, measured in the audit for context, is 57% of held-out trials running during 2020-2021 against 3% of train.

## Features, models, evaluation

Not started.

## Limitations

To be written with the results. Known so far: latest-record fields, censoring of recent registrations, the selection effect of using resolved trials only, and the missing record history.

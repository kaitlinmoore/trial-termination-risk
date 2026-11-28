# Methodology

Work in progress. The cohort, labels and split below are approved; everything downstream of them is exploratory. Instrument changes are logged in [changelog.md](changelog.md); the audit behind these choices is in [data_audit.md](data_audit.md).

## Data

### Sources

- **AACT** (Clinical Trials Transformation Initiative), flat-file snapshot: the permanent monthly archive of 2026-11-01 (`20261101_export_ctgov.zip`, 49 pipe-delimited tables), read in place with DuckDB. One snapshot for the whole project; version, checksum and access date are in `configs/data_sources.yaml`.
- **AACT monthly archives, 2017-2020**: the archive view, an early copy of each 2017-2019 registration's record (see below). Catalogued in `configs/archives.yaml`.
- **ClinicalTrials.gov record history**: not used. Its endpoints refuse scripted clients; the routes checked are described in the audit (H6).

AACT holds only the latest version of each record. Every field taken from the pinned snapshot is a latest-record value, and each feature will carry its source: `latest` (pinned snapshot) or `archive` (the archive view).

### Archive view (exploratory)

**Catalog.** AACT lists 48 permanent monthly archives from 2017-01-05 to 2020-12-01. Dates in 2017 and early 2018 are irregular (gaps of up to about 45 days); from 2018-04-01 they fall on the 1st. `configs/archives.yaml` records each archive's date, AACT id, listed size and URL, and whether it is needed. Once an archive is downloaded, it also records the zip's name, byte size, SHA-256 and real number of tables. AACT's listed file counts are unreliable (52 listed; the 2017-02-18 zip holds 40). Downloads sit behind a free AACT account: one unauthenticated request for an archive URL was redirected to the sign-in page, so archives are downloaded by hand.

**Matching rule** (`archives/catalog.py`; match table `DATA_DIR/derived/archive_match_v1.parquet`, its own table keyed on `nct_id`). Each cohort trial with role `heldout` or `drift_dev` is matched to the first archive dated strictly after its `study_first_posted_date`. The rule is strictly after because an archive is built from data processed the day before its date: the 2017-02-18 archive holds every trial first posted on or before 2017-02-17 and none posted later. Matching uses posting and archive dates only.

Of 5,371 trials (3,559 held-out, 1,812 drift_dev), 5,366 are matched. Five were first posted on or after the last archive (2020-12-01) and have none. 141 were posted on an archive's own date and go to the next one. 45 archives serve at least one trial: 37 dated before 2020-03-01 (29.0 GiB listed) and 8 on or after it (8.3 GiB). The later eight serve 14 trials that were posted late. The 2017-01-05 archive serves none. Full tables are in [archive_matching.md](archive_matching.md).

**Lag as a limitation.** The archive copy is not the as-registered record: edits made between first posting and the archive date are already in it. Days from first posting to the matched archive:

| Role | Trials matched | Median | p90 | Max |
|---|---|---|---|---|
| heldout (2017-2018) | 3,558 | 15 | 30 | 44 |
| drift_dev (2019) | 1,808 | 16 | 28 | 31 |

From registration (first submitted) to the archive, the median is 27 days for held-out and 22 for drift_dev (p90 52 and 40). A few trials were posted long after registration (up to 1,303 days), so their archive copy is close to posting but far from registration. The lag is shorter than the audit's earlier estimate, which assumed archives on the 1st of every month. Drift between the archive view and the latest record is measured on drift_dev trials, not here.

**Compatibility and mapping** (`archives/mapping.py`, version `archive_mapping_v1`; report in [archive_compatibility.md](archive_compatibility.md)). The 2017-02-18 archive has 40 of the pinned snapshot's 49 tables; the nine missing ones are not needed. It names the registration date `first_received_date` (equal to `study_first_submitted_date` for all 236,949 trials in both) and has no first-posted date, so matching takes the posting date from the pinned snapshot. Values are spelled differently ("Phase 2", "Anticipated", "U.S. Fed") and are mapped to the pinned snapshot's canonical forms; a value with no mapping stops extraction. Points that need care:

- Masking is a mix of old wording ("Double Blind") and lists of masked roles. It is mapped to the number of masked roles, taken from the role list or the four role flags; old wording without flags falls back to its own level (DOUBLE or SINGLE).
- Month-only dates (98% of start and completion dates in this archive) are stored on the 1st of the month, while the pinned snapshot uses the last day. They are moved to month end and flagged `<date>_month_only`.
- Lead sponsor class has four values in the archive (`Industry`, `Other`, `NIH`, `U.S. Fed`) against nine now. The later classes (`OTHER_GOV`, `NETWORK`, `INDIV`, `AMBIG`, `UNKNOWN`) split what the archive calls `Other`; `INDUSTRY` means the same in both.
- Fields introduced by the January 2017 registry rule (FDA-regulated flags, start-date type) are empty for most records in early 2017.
- `browse_conditions` has no `mesh_type`, so listed MeSH terms and their ancestors cannot be told apart.

For trials registered before 2017, which belong to no protected band, mapped archive values equal the pinned values for 95.7-99.5% of trials on fields that rarely change after registration: study type, masking, primary purpose, intervention model, intervention types, arm types and lead sponsor class. Fields that change as a trial runs (status, enrollment type, completion dates) agree less, as expected.

**Extraction** (`archives/extract.py`). For each archive, the matched trials' rows are taken from ten tables (`studies`, `sponsors`, `designs`, `design_groups`, `interventions`, `browse_conditions`, `countries`, `facilities`, `eligibilities`, `calculated_values`), restricted to the columns the features need, mapped, and written as parquet under `DATA_DIR/archives/<YYYYMMDD>/extracted/` with `archive_date` and `mapping_version` on every row. Titles, descriptions and `why_stopped` are not kept. On 2017-02-18, the 165 matched trials give 335 KB of parquet, from 912 MB of unpacked text in the needed tables (3.9 GB for the whole archive; the zip is 652 MB).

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

**Exposure definition:** a trial is exposed when the interval from its as-registered planned start date to its as-registered planned primary completion date overlaps 2020-03-01 to 2021-12-31. The planned dates come from the archive view (the first AACT monthly archive after the trial's first posting), not the latest record, because the latest record holds actual dates written after the outcome was known. The definition is set here; it is implemented with the evaluation step. Latest-record exposure, measured in the audit for context over the same window, is 54% of held-out trials running during the window against 3% of train.

## Features, models, evaluation

Not started.

## Limitations

To be written with the results. Known so far: latest-record fields, censoring of recent registrations, the selection effect of using resolved trials only, the missing record history before 2017, and the archive lag (the archive view includes edits made in the weeks between first posting and the archive date; median 15-16 days, p90 28-30).

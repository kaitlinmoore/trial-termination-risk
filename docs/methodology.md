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

**Matching rule** (`archives/catalog.py`; match tables under `DATA_DIR/derived/`, each its own table keyed on `nct_id`). Each cohort trial with role `heldout` or `drift_dev` is matched to the first archive dated strictly after its `study_first_posted_date` **that holds its record** (matching v3, `archive_match_v3`, approved 2026-12-01). The lower bound is strictly after because an archive is built from data processed the day before its date: the 2017-02-18 archive holds every trial first posted on or before 2017-02-17 and none posted later. From there, v3 moves to the first archive whose `studies` table contains the trial's `nct_id`. Each archive's set of ids is read once and cached beside its zip (`archives/record_index.py`); only the `nct_id` column is read. Matching uses posting dates, archive dates and record presence only. Matching v1 (strictly after) and v2 (v1 plus the delayed-posting flag) are kept.

Of 5,371 trials (3,559 held-out, 1,812 drift_dev), 5,366 are matched. Five were first posted on or after the last archive (2020-12-01) and have none. No trial is in range but missing from every archive. 141 were posted on an archive's own date and go to the next one. 45 archives serve at least one trial: 37 dated before 2020-03-01 (29.0 GiB listed) and 8 on or after it (8.3 GiB). The later eight serve 14 trials (9 drift_dev, 5 held-out) that were posted late; they are downloaded and used, and 13 of the 14 carry the delayed-posting flag. The 2017-01-05 archive serves none. All 48 zips are on disk and kept, with checksums in the catalog. Full tables are in [archive_matching.md](archive_matching.md).

**Membership re-check** ([archive_membership.md](archive_membership.md)). On the first needed archive dated the 1st (2018-02-01, processed 2018-01-31), none of the 105 records first posted on 2018-02-01 is present, and every record posted in the week before is. Strictly-after holds on a 1st-of-month archive. Seven held-out or drift_dev trials were posted that day and go to the next archive.

**Why membership (v3).** Under strictly-after alone, 259 held-out trials were absent from their matched archive. All were matched to an archive from 2017-03-09 to 2017-12-17: in the archives from 2017-03-09 to 2017-08-11, 15-53% of each archive's matched trials were missing, and later archives missed 0-4%. Each 2017 archive's records carry processing dates up to a few days before its date, and 227 of the 259 were posted before that cutoff. So in 2017, new records appear to have entered AACT weeks after first posting. Under v3 all 259 move to a later archive: 230 by one archive and 29 by two. No drift_dev trial moves, and from 2018 on no trial does.

**Lag as a limitation.** The archive copy is not the as-registered record: edits made between first posting and the archive date are already in it. Days from first posting to the matched archive:

| Role | Trials matched | Median | p90 | Max |
|---|---|---|---|---|
| heldout (2017-2018), all | 3,558 | 17 | 36 | 87 |
| heldout, archive moved under v3 | 259 | 42 | 57 | 87 |
| heldout, archive unchanged | 3,299 | 16 | 30 | 44 |
| drift_dev (2019) | 1,808 | 16 | 28 | 31 |

The 259 moved trials have a longer lag, so their archive copy includes more post-posting edits; the drift measured on drift_dev (median lag 16 days) may understate drift for them. From registration (first submitted) to the archive, the median is 29 days for held-out and 22 for drift_dev (p90 57 and 40). A few trials were posted long after registration (up to 1,303 days), so their archive copy is close to posting but far from registration. The lag is shorter than the audit's earlier estimate, which assumed archives on the 1st of every month. Drift between the archive view and the latest record is measured on drift_dev trials, not here.

**Compatibility and mapping** (`archives/mapping.py`, now `archive_mapping_v3`; reports in [archive_compatibility.md](archive_compatibility.md) and [archive_vocabulary.md](archive_vocabulary.md)). The 2017-02-18 archive has 40 of the pinned snapshot's 49 tables; the nine missing ones are not needed. It names the registration date `first_received_date` (equal to `study_first_submitted_date` for all 236,949 trials in both) and has no first-posted date, so matching takes the posting date from the pinned snapshot. Values are spelled differently ("Phase 2", "Anticipated", "U.S. Fed") and are mapped to the pinned snapshot's canonical forms; a value with no mapping stops extraction. Points that need care:

- Masking is a mix of old wording ("Double Blind") and lists of masked roles. It is mapped to the number of masked roles, taken from the role list or the four role flags; old wording without flags falls back to its own level (DOUBLE or SINGLE).
- Month-only dates (98% of start and completion dates in this archive) are stored on the 1st of the month, while the pinned snapshot uses the last day. They are moved to month end and flagged `<date>_month_only`.
- Lead sponsor class has four values in the archive (`Industry`, `Other`, `NIH`, `U.S. Fed`) against nine now. The later classes (`OTHER_GOV`, `NETWORK`, `INDIV`, `AMBIG`, `UNKNOWN`) split what the archive calls `Other`; `INDUSTRY` means the same in both.
- Fields introduced by the January 2017 registry rule (FDA-regulated flags, start-date type) are empty for most records in early 2017.
- `browse_conditions` has no `mesh_type`, so listed MeSH terms and their ancestors cannot be told apart.
- Allocation is empty for single-group designs in the 2017 archives, where the pinned snapshot says `NA`. Version 2 maps a NULL allocation to `NA` when the intervention model is single-group, and leaves a stated allocation as written. On pre-2017 registrations, allocation agreement with the pinned value rises from 0.778 to 0.972.
- Strict mapping also covers dates and counts (v2): a date or month-year text in no known form, or a count that is not a number, stops extraction instead of becoming NULL.
- Across the series, columns change once: archives from 2018-02-01 to 2018-05-01 carry both `first_received_date` and `study_first_submitted_date`, and from 2018-06-01 only the new name. The rename rule covers both. Values change twice. From 2017-09-06 masking is written as a Title Case count (`None`, `Single` ... `Quadruple`); from 2020-06-01 a single-group allocation is written `N/A`. Under v2, strict extraction stopped 37 of the 45 needed archives on these spellings. Version 3 maps them to the canonical count and to `NA`. Where role flags are set, the Title Case level always equals the number of flags. On pre-2017 registrations it agrees with the pinned masking for 98.9-99.5% of trials (2017-09-06, 2019-06-01 and 2020-07-01 archives). A survey of every needed archive ([archive_vocabulary.md](archive_vocabulary.md)) finds no other unmapped value in any matched trial; the remaining unmapped values are observational-only (`Random Sample`, `Case`, `Control`, `Treatment Comparison`) and stay a hard stop.

For trials registered before 2017, which belong to no protected band, mapped archive values equal the pinned values for 95.7-99.5% of trials on fields that rarely change after registration: study type, masking, primary purpose, intervention model, intervention types, arm types and lead sponsor class. Fields that change as a trial runs (status, enrollment type, completion dates) agree less, as expected.

**Extraction** (`archives/extract.py`; per-archive figures in [archive_extraction.md](archive_extraction.md)). For each archive, the matched trials' rows are taken from eleven tables (`studies`, `sponsors`, `designs`, `design_groups`, `interventions`, `browse_conditions`, `design_outcomes`, `countries`, `facilities`, `eligibilities`, `calculated_values`), restricted to the columns the features need, mapped, and written as parquet under `DATA_DIR/archives/<YYYYMMDD>/extracted/` with `archive_date` and `mapping_version` on every row. Titles, descriptions and `why_stopped` are not kept; from `design_outcomes` only the outcome type of each row is kept, never the measure, time frame or description. Only these tables are unpacked, to a temporary folder that is removed afterwards; zips are only read. The run is incremental: an archive already extracted with the current mapping and the same trials is skipped, and output replaces an earlier extraction only when every table is done. All 45 needed archives are extracted with `archive_mapping_v3` (11.5 MiB of parquet). Moving to matching v3 changed the trial sets of 11 archives (2017-03-09 to 2018-02-01), which the incremental runner re-extracted (1.1 minutes); the other 34 were skipped as current. Archive view v3 added `design_outcomes` for the outcome counts, so all 45 archives were re-extracted (8.7 minutes; 11.7 MiB of parquet) with no stop. A vocabulary survey of every needed archive ([archive_vocabulary.md](archive_vocabulary.md)) finds only `primary`, `secondary` and `other`, the pinned snapshot's spellings, so no value is translated and the mapping version stays `archive_mapping_v3`; the outcome-type vocabulary is listed so strict mapping stops on any other spelling.

**Archive view and coverage** (`archives/view.py`; [archive_view.md](archive_view.md); settings in `configs/archive_view_v3.yaml`). The extractions are assembled into `DATA_DIR/derived/archive_view_v3/` (v1, built on strictly-after matching, and v2 are kept): one parquet per table keyed on `nct_id`, every row from the trial's matched archive and carrying the match version, plus a coverage table that says, for each held-out and drift_dev trial, whether it is in the view and why not. A schema check (fixed columns and types, one row per trial in the one-row tables, one mapping version, canonical vocabularies) must pass before anything is written or read. The cohort table is not changed. View v3 differs from v2 only by the `design_outcomes` table (47,875 rows for 5,344 of the 5,366 trials in the view): the other ten tables hold the same rows (46 of 10,716 browse-term rows come out in a different order within their trial, which no feature depends on), and coverage is unchanged.

| Role | Trials | In the view | No archive in range | Not in its matched archive |
|---|---|---|---|---|
| drift_dev (2019) | 1,812 | 1,808 | 4 | 0 |
| heldout (2017-2018) | 3,559 | 3,558 | 1 | 0 |

Under v1 (strictly after), 259 held-out trials were not in their matched archive; v3 places all of them. The drift measurement on drift_dev was re-run on view v2 and is unchanged, as expected, since no drift_dev trial moved.

**Delayed posting** (`configs/archive_view_v2.yaml`, approved 2026-12-01, carried unchanged into `archive_view_v3.yaml`; match tables `archive_match_v2` and `archive_match_v3`). A trial first posted long after registration has an archive copy far from registration. Matching v2 adds `posting_lag_days` (registration to first posting) and a `delayed_posting` flag to the match table; v1 is kept. The threshold is 60 days. Across all cohort roles the median lag is 4 days, p95 39 and p97 59; 2.9% of cohort trials exceed 60 days. Below it, with the archive lag (at most 44 days, or 87 for the 259 trials whose 2017 record reached AACT late), every archive copy is within about three and a half months of registration (five months for those 259). The flag marks 130 held-out and 53 drift_dev trials. They stay in the view and are excluded in a sensitivity analysis.

**Drift on 2019 registrations** (`archives/drift.py`; [drift_2019.md](drift_2019.md); exploratory). For the 1,808 drift_dev trials in the view, each candidate RQ1 field is compared between the archive view and the latest record. Both views are read through the same extraction and mapping code. The comparison reports the share of trials whose value differs, split into value-to-value, filled in later and emptied, plus the size of numeric changes and date shifts. Lead sponsor class is compared on the coarse grouping. Therapeutic area is not compared, because it comes from latest-record MeSH terms in both views. Eligibility criteria are compared by hash and length only. The registry re-formatted all criteria text after 2019 (line-break and bullet markup), so a content-level hash (letters and digits only) separates real edits from formatting. No held-out trial is used.

- Rarely changed (under 2% of trials): study type, coarse lead sponsor class, primary purpose, gender, healthy volunteers, FDA-regulated device.
- Changed for 2-5%: phase (3.0%), masking, intervention model and intervention types (3.4% each), minimum and maximum age, allocation (4.5%), DMC (4.6%), FDA-regulated drug.
- Changed for 6-12%: collaborator classes (6.1%), number of arms (11.7%).
- Changed for most trials: number of countries (56%), start date (69%; 48% at month precision), number of sites (71%), enrollment (80%; median ratio 1.01, p10 0.13), enrollment type and date types (65-85%, nearly all estimated to actual), primary completion and completion dates (89%; median shift +170 days), criteria content (50%).

Excluding delayed-posting trials changes no share by more than 1.1 points. Trials registered in 2019 ran through the pandemic, so date and enrollment drift here may be larger than for the 2017-2018 held-out trials.

**Stable-field set** (`configs/features_stable_v1.yaml`, approved 2026-12-01). A field counts as stable when it changes for fewer than 5% of drift_dev trials. Stable fields can be read from the latest record of training trials for the honest model. Under that threshold the set is study type, phase, coarse lead sponsor class, allocation, masking, intervention model, primary purpose, intervention types, minimum and maximum age, gender, healthy volunteers, DMC and both FDA-regulated flags. Number of arms, enrollment, all dates, sites, countries and criteria text are not stable. A sensitivity set adds collaborator classes (6.1%), the only field between 5% and 10%. With about 1,800 trials, the shares near 5% (allocation, DMC, maximum age) are within about one point of the threshold. Outcome counts, measured once view v3 existed, change for 18.4% (primary) and 44.7% (secondary) of drift_dev trials, so they are not stable and the set is unchanged.

### Cohort (`configs/cohort_v1.yaml`, approved)

Interventional; phase `PHASE2`, `PHASE2/PHASE3` or `PHASE3`; lead sponsor class `INDUSTRY`; registered (`study_first_submitted_date`) on or after 2008-01-01 and before 2019-01-01. The window is keyed on registration date, never start date, because registration date is fixed on day one and start date can be revised or missing.

Phase, study type and sponsor class are filtered on their latest-record values. On 2019 registrations (exploratory, [drift_2019.md](drift_2019.md)), they differ from the archive copy for 3.0%, 0.3% and 0.5% of trials (sponsor class on the coarse grouping). Both directions are measured on 2019 registrations ([cohort_filter_drift.md](cohort_filter_drift.md), `archives/cohort_drift.py`, exploratory):

- **Entered after registration:** 32 of 1,808 drift_dev trials (1.8%) fail the filter on their archive values.
- **Left after registration:** every 2019 registration that fails the filter on its latest record (30,661 trials) is matched to its archive with the v3 rule. Only its study type, phase and lead sponsor class are read from the archive. 26 of them pass on archive values: 1.4% of the 1,802 trials the filter would keep on archive values.
- **Net:** the cohort is 6 trials (0.3%) larger on latest values. 58 trials (3.2% of the union) are in one version and not the other.
- **Driving fields:** phase drives both directions (24 trials each way), then sponsor class (9 in, 2 out) and study type (6 in). The figures barely change without delayed-posting trials.

The training years (2008-2016) have no archive view, so the filter can't be applied to as-registered values there. How to treat the misclassification is open: the proposal in [cohort_filter_drift.md](cohort_filter_drift.md) is to state it as a limitation and add a held-out sensitivity on the trials that also pass on archive values.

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

**Exposure definition:** a trial is exposed when the interval from its as-registered planned start date to its as-registered planned primary completion date overlaps 2020-03-01 to 2021-12-31. The planned dates come from the archive view (the first AACT monthly archive after the trial's first posting), not the latest record, because the latest record holds actual dates written after the outcome was known. The flag is built per held-out and drift_dev trial in `DATA_DIR/derived/heldout_flags_v2.parquet` (same rules as `heldout_flags_v1`, read from view v3) (`features/flags.py`; null when the trial has no archive view or a date is missing). Latest-record exposure, measured in the audit for context over the same window, is 54% of held-out trials running during the window against 3% of train.

## Features (exploratory)

Feature dictionary `configs/features_v2.yaml` (v1, `configs/features_v1.yaml`, is kept with its tables); the generated reference is `docs/features.md`, and descriptive checks are in `docs/feature_checks.md`. Code: `src/trial_termination_risk/features/`.

**Two tables, one layout.** `features_latest_v2` holds every cohort-table trial built from the latest record (pinned snapshot). `features_archive_v2` holds the held-out and drift_dev trials in archive view v3 (3,558 and 1,808; the 5 trials without an archive view are absent). Both have the same columns, keyed on `nct_id`, with `view`, `feature_version`, the snapshot date and, in the archive table, the archive view and match versions. The latest view is read from the snapshot through the archive extraction code, so both views share one layout and one vocabulary, and the same group functions build both. A schema contract (`features/schema.py`, contract tests in `tests/contract/test_feature_schema.py`) fixes columns, dtypes, allowed values and ranges, requires unique trials and the dictionary's version, forbids label, status and `why_stopped` columns, and checks that every column not built from the view is identical across the two tables. Against v1, v2 adds three outcome columns and changes only the two sponsor-history columns the buffer affects; every other column is identical for every trial.

**Source tags.** Every feature carries one of three source rules:
- `view`: built from whichever view is requested. In the archive table these are as-registered values; in the latest table, values as last written (actual enrollment and dates for closed trials).
- `latest_always`: therapeutic area, from the latest record's MeSH browse terms in both tables. NLM assigns these terms, not sponsors, so the latest record is the better-coded copy.
- `point_in_time`: sponsor history, built from trials registered and resolved before the trial's registration date. The same value goes into both tables.

**Groups.** Design (phase, allocation, masking, intervention model, primary purpose, intervention types as indicators, number of arms); eligibility (minimum and maximum age in years with no-limit indicators, sex, healthy volunteers, criteria item counts and length); scale (enrollment and its type, facility rows, countries not marked removed); timing (planned duration from start to primary completion as written in the view); outcomes (number of primary and of secondary outcomes); oversight (DMC and both FDA-regulated flags); sponsors (collaborator count and coarse collaborator classes); therapeutic area (18 top-level MeSH headings: the C tree plus F03 Mental Disorders, with headings held by under 2% of train trials pooled as `other`, and `ta_no_mesh`); sponsor history. Phases outside the cohort rule, which only an archive record can hold, are one `OTHER` level.

**Outcome counts** (feature v2). The number of primary and of secondary outcomes, counted from `design_outcomes` rows by type in each view; "other" pre-specified outcomes are not counted, and no measure or description text is extracted or stored. A record with no outcome rows at all is a gap rather than a trial with zero outcomes (0.4% of train trials in the latest record; none in validation; 0.1% of drift_dev archive records): both counts are null and `outcomes_none_listed` is true. A record with outcomes but no secondary ones has a secondary count of 0. Both counts drift: on drift_dev they differ between views for 18.4% (primary) and 44.8% (secondary) of trials, so they are in `full` only.

**Missing values.** Categories get a `MISSING` level (this covers the FDA-regulated flags, mostly empty before 2017, and `has_dmc`, NULL in 15-17% of records). A maximum age of NULL or N/A means no upper limit: the age is null and `max_age_none` is true, never zero (the same for minimum age, and for the outcome counts with `outcomes_none_listed`). No rows in a child table means the record lists none (counts 0, indicators false). Numeric fields such as enrollment stay null for the model step to handle. Month-only dates are the last day of their month in both views, and `planned_duration_month_only` marks durations accurate only to about a month. Start-date type is not a feature; dates feed planned duration only.

**Eligibility counts across formats.** The registry rewrote criteria layout after 2019 (archives: `~` breaks, fixed-width wrapping, `-` bullets; latest: `*` bullets, escapes). Counts are top-level list items per section: escapes are undone, headings open sections, and a bullet or enumerator counts only when it is no deeper than the list's current indentation, so wrapped continuation lines and sub-items in the archive layout are not counted. Length is the number of letters and digits. On drift_dev trials whose content is unchanged between views, inclusion counts agree for 97.8% and exclusion counts for 98.1%, and length for 100% (`docs/feature_checks.md`).

**Sponsor history** (approved 2026-12-01). The prior-trial population is every interventional Phase 2, 2/3 or 3 trial with an industry lead sponsor in the pinned snapshot, any registration date (47,663 trials; the cohort filter on latest-record values without the window). For trial T registered on date r, with sponsor key S: `sponsor_prior_registered` counts S's population trials registered strictly before r; `sponsor_prior_resolved` counts those completed or terminated that resolved at least 90 days before r, where a trial resolves at the later of its registration date and its resolution date (completion date, else primary completion date, from the latest record); `sponsor_prior_termination_rate` is the terminated share among them, smoothed toward the pooled share over all sponsors under the same 90-day rule, with 10 pseudo-trials. A trial still running then counts toward the registered count only. The 90-day buffer allows for the registry showing a new status weeks after the actual completion date (tested at 89, 90 and 91 days); it raises the share of trials with no prior resolved trial from 17.8% to 19.2% in train, 22.0% to 22.5% in validation and 26.2% to 27.7% in drift_dev. Earlier trials' outcomes, including those of held-out-era trials resolved before a later trial's registration, enter its history as the point-in-time information they were. Sponsor keys come from rule-based normalization (accents, case, punctuation, legal suffixes) that also cuts clauses written onto old records after an acquisition ("Wyeth is now a wholly owned subsidiary of Pfizer" becomes Wyeth, "AbbVie (prior sponsor, Abbott)" becomes Abbott), then a curated alias file for the 100 largest sponsors (`configs/sponsor_aliases_v1.csv`: spellings, renames back to the registering company, and divisions owned by the same parent through the whole window; companies acquired during 2008-2018 keep their own key). 5,997 raw names become 5,852 keys.

**Feature sets for the three held-out conditions** (approved 2026-12-01; rules in the dictionary's `feature_set_rules`, checked by tests).
- `full` (65 columns): every feature except the two FDA-regulated flags. Published-style and near-registration conditions.
- `honest` (26 columns): the features measured as the 15 stable fields (`configs/features_stable_v1.yaml`) except the FDA-regulated flags, plus the three sponsor-history columns. Study type and lead sponsor class have no feature, being constant in the cohort on the latest record. Sponsor history is identical across views by construction, so it can't add to the leakage gap.
- `honest_plus_collaborators` (30 columns): honest plus the coarse collaborator classes (6.1% drift).
- `honest_plus_ta` (46 columns): honest plus the therapeutic-area columns. A variant, not part of honest: therapeutic area is identical across views by construction, but conditions can be edited after registration and the old archives can't measure that (they lack MeSH ancestor rows).

The FDA-regulated flags stay in both tables but no set uses them. In the latest record they are MISSING for 93% of train and 67% of validation trials (the fields began in 2017) against under 1% of drift_dev, so in training they encode registration era rather than design. On drift_dev each honest record feature differs between views for the same share of trials the drift report gives for its field (all under 5%); 23.3% of drift_dev trials have at least one honest column that differs.

**Held-out flags** (`heldout_flags_v2`, held-out and drift_dev; identical to `heldout_flags_v1` apart from the view version): `far_copy` (delayed posting over 60 days, or a moved archive under matching v3), `archive_filter_pass` (the archive record passes the cohort filter), `covid_exposed` (above), and `has_archive_view`. For held-out only coverage counts are reported.

## Models (exploratory)

Code: `src/trial_termination_risk/models/`. Selection record: `configs/models_v2.yaml` (generated, status `selected (exploratory)`); `configs/models_v1.yaml` is kept as the record of the first model step's selection under the earlier rule. Generated results: `docs/model_dev_results.md` (validation) and `docs/model_dev_preview.md` (development preview). Calibration, tier cut points and subgroup reporting by therapeutic area and COVID stratum are a later step.

**Data and the held-out guard.** Models train on the train band (registered 2008-2014) and are selected on the validation band (2015-2016), both on the latest record, RQ1-eligible trials only (completed = 0, terminated = 1). Feature columns come from the dictionary's feature sets (`feature_columns(set_name)`), never from a list in model code. Labels are read from the cohort table with a role filter inside the parquet reader, so rows of roles not asked for are never read; asking for the held-out role raises an error unless a confirmatory flag is passed, and nothing before the confirmatory run passes it (tested). The sensitivity label (unknown status counted as terminated) is available to the loader and is not used for selection.

**Library** (settled 2026-12-05). One model family for every feature set: gradient-boosted trees with **XGBoost** (the CPU build, `xgboost-cpu`). XGBoost is the library of the two closest published termination models (Elkin and Zhu 2021; Kavalci and Hartshorn 2023; see [related_work.md](related_work.md)), so the published-style condition follows the prior work more closely. LightGBM, logistic regression and the base rate are **reference results**: run on the same trials, reported and saved, never selected and never used downstream. The library may change before the freeze; a change after calibration (deliverable 9) reruns calibration and tiers.

**Preprocessing** (approved 2026-12-05; fitted on train only, then applied unchanged to validation and to either view):
- *Logistic regression:* one-hot encoding of category features over the levels seen in train (a level first seen later encodes as all zeros); boolean and multi-hot columns as 0/1; integer features, which are all counts or day spans, `log1p`-transformed (they are right-skewed), then median-imputed with a missing indicator for each column that has nulls in train, then standardized; float features (ages, the sponsor termination rate) imputed and standardized without the log. The encoding of each column follows its dictionary type.
- *Gradient boosting (XGBoost and LightGBM):* one frame builder for both libraries, so a difference between them can't come from their inputs. Nulls are left for each library's native handling; category features are pandas categoricals whose levels are the dictionary's allowed values, so every band and view shares one coding (XGBoost reads them with `enable_categorical=True`). Nothing is learned from data in this step.
- *Negative planned durations:* set to null and handled as missing. None occur in train, validation or drift_dev on either view, so the rule changes no value now.

**Families and search** (budget settled 2026-12-05).
- *XGBoost (selected):* `tree_method="hist"`, CPU, fixed thread count, 24 configurations drawn at random (fixed seed) from a 972-point grid translated from the LightGBM one: maximum depth 3-6 (depth-wise trees with up to 8-64 leaves, for LightGBM's leaf caps of 7-63), learning rate 0.02-0.1, minimum child weight 2, 5 or 10 (a sum of hessians, about 0.11 per trial at the train prevalence, so roughly LightGBM's minimum leaf sizes of 20, 50 and 100 trials), column and row subsampling, and L2 as in LightGBM. The grids have the same shape and the draws the same seed, so candidate i of each library sits at the same grid position.
- *LightGBM (reference):* 24 configurations from a grid over leaves (7-63), learning rate (0.02-0.1), minimum leaf size (20-100), column and row subsampling and L2.
- For both tree libraries the number of rounds is set by early stopping on log loss, fitting on train years 2008-2013 and stopping on 2014; the model is then refit on the whole train band with that many rounds. Validation never enters a fit.
- *Logistic regression (reference):* L2 penalty, lbfgs, C over {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10}.
- *Base rate (reference):* every trial scored at the train prevalence.

**Selection** (metric settled 2026-12-01, tie margin 2026-12-05). Within XGBoost, for each feature set: the configuration with the highest validation AUPRC, where every candidate within **0.001** of the best (absolute difference, not rounding) counts as tied, and the lowest Brier score among the tied wins. The same rule picks each reference family's best configuration. Every metric is reported. The selected XGBoost configuration and the best LightGBM configuration of each set are refit with five seeds (0-4), and the mean and SD of each validation metric reported; selection stays with the seed-0 search. Until 2026-12-05 the rule chose across families and compared AUPRC rounded to three decimals (`models_v1.yaml`); values a hair apart could fall on either side of a rounding boundary, which the absolute margin avoids.

**Metrics.** AUROC, AUPRC (average precision), Brier score, log loss, and capture of terminations in the top 10% and 20% of scores (ties at the cut-off shared in proportion), with 95% percentile bootstrap CIs over 1,000 resamples of trials; reliability-curve data in ten equal-count bins (uncalibrated); point metrics by phase. Paired comparisons resample trials once per draw for every score vector involved, including differences between two gaps. The metric code is checked in tests against scikit-learn and against synthetic cases with known answers.

**Library check** (rule written 2026-12-05, before any XGBoost result). For `full` and `honest`: the validation AUPRC difference XGBoost minus LightGBM, each library's selected configuration at seed 0 on the same trials, with a paired bootstrap 95% CI (1,000 resamples), and the 5-seed means of both libraries and their difference. The check is triggered only if XGBoost is worse, the paired CI excludes zero, the seed means agree in direction, and the seed-mean gap is at least 0.01 AUPRC. A trigger switches nothing automatically: the setup is checked for comparability (category encoding, missing values, the translated search space, early stopping) and the choice of library is made and logged in the changelog. The result is in `docs/model_dev_results.md` and `models_v2.yaml`.

**Leakage-gap decomposition** (exploratory, settled 2026-12-05). The selected XGBoost `full` configuration is refit with its hyperparameters fixed (including the number of rounds; no new search), once per removed group: enrollment on its own (enrollment and enrollment type), then, one at a time, the columns of each other dictionary feature group that are in `full` but not in `honest` (the rest of scale, timing, eligibility text counts, the design column number of arms, collaborators, outcome counts, therapeutic area). The groups are derived from the feature dictionary in code, not listed by hand. Each reduced model is scored on validation and its leakage gap (1 - 2) is computed in the development preview, next to the full model's, with the change from the full model's gap. Contributions are not additive, and correlated features can stand in for a removed group, so a group's effect on the gap is a lower bound on what it carries, not an exact share.

**Honest-set comparison** (exploratory, settled 2026-12-05). The selected XGBoost `honest` and `honest_plus_ta` models on the same validation trials, with paired bootstrap CIs on the AUPRC, AUROC and Brier differences. It is reported for review; `honest` stays the primary honest set.

**Runs.** Each feature set and family is one run under `DATA_DIR/models/<run_id>/`, as are the seed refits and the decomposition refits: its search space, candidate table with validation metrics, the selected candidate's fitted model and transforms, its validation scores, the feature set's columns, the data versions (feature dictionary, snapshot, cohort and split), the seed, package versions and the git commit. Both tree libraries run with a fixed thread count (LightGBM also in deterministic mode), and tests check that small runs repeat exactly.

**Associations.** Gain shares (total split gain per column) for the selected XGBoost `full` and `honest` models, with LightGBM's as reference, read from their fit on train. They describe what a fitted model uses, not why trials terminate, and gain favors columns with many split points. Latest-record fields written when a trial closes (actual enrollment, sites) are reported as candidate leakage signals, alongside train-band medians by outcome; nothing is removed on that basis.

**Development preview** (settled 2026-12-01; both libraries from 2026-12-05). After selection is recorded and committed, the three conditions are scored on drift_dev trials (registered 2019, in no modeling band) that are resolved in the snapshot and have both views: (1) published-style, the `full` model on the latest record; (2) near registration (named "at registration" before 2026-12-05), the same model on the archive view; (3) honest, the `honest` model on the archive view. Each condition is scored with XGBoost (primary) and LightGBM (reference), and the preview reports each library's gaps (1 - 2, 1 - 3, 3 - 2) with paired CIs and the paired difference between the two libraries' leakage gaps, to show whether the gap is of similar size under both. The decomposition's reduced models are scored on both views too. Every condition, library and reduced model scores the same trials (checked on `nct_id` and label). The preview script refuses to run unless the selection file has the selected status and is committed unchanged, and it records its time and the selection commit. It is a rehearsal of the held-out computation, never used for selection: only about 78% of 2019 registrations have resolved, and the resolved ones lean toward short trials.

## Limitations

To be written with the results. Known so far: latest-record fields, censoring of recent registrations, the selection effect of using resolved trials only, the missing record history before 2017, the archive lag, stated from registration. The archive view, which condition 2 (near registration) scores, is the first archive copy after first posting: a median of 29 days after registration (first submitted) for held-out trials (p90 57) and 22 days for drift_dev (p90 40) ([archive_matching.md](archive_matching.md)). That span includes the registry's review between submission and first posting (cohort median 6 days, p90 24, over every cohort registration from 2008 in the snapshot, [data_audit_tables.md](data_audit_tables.md); held-out median 8, p90 32, drift_dev median 4, p90 21, [archive_matching.md](archive_matching.md)), whose edits are also invisible, since only the posted version is public. Condition 2 therefore scores this near-registration copy, not the record as submitted: edits made in either window are already in it, so the measured leakage gap leaves out whatever they changed. From first posting to the archive the lag is a median of 16-17 days (p90 28-36), and 42 days for the 259 held-out trials whose 2017 record reached AACT late (Archive view, above). and cohort-filter misclassification from latest-record filter fields (on 2019 registrations, 1.8% entered after registration and 1.4% left; net 0.3%). Sponsor history reads names and statuses from the latest record: renames the normalization can't undo (trials now listed under "Merck Sharp & Dohme LLC" or "Organon" whichever company registered them) merge or split histories, and a trial's status may have reached the registry after its actual completion date (the 90-day resolution buffer allows for that lag; a status first shown later still enters a history early, and the lag itself is not measured). The FDA-regulated flags are missing in the latest record for 93% of train and 67% of validation trials (the fields arrived in 2017), so in training they mostly mark registration era; they are therefore in no model feature set. Outcome counts are edited after registration for 18-45% of drift_dev trials, so they are kept out of the honest sets; in the `full` model they can add to the leakage gap.

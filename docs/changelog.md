# Changelog

Instrument and design changes, one line each: date | instrument | change | reason. Each entry says whether held-out data was involved.

- 2026-11-25 | cohort | cohort_v1 proposed: interventional; Phase 2, Phase 2/3, Phase 3; lead sponsor class industry; registered on or after 2008-01-01; upper bound from the audit | initial population for RQ1; registration-date key so the window never depends on later edits. Held-out data: status counts and metadata only.
- 2026-11-27 | cohort | cohort_v1 gains `proposed_registered_before: 2019-01-01` (informational; `registered_before` stays null until approved) and the exact AACT strings matched | the audit shows the resolved share falling below 0.8 from registration year 2019. Held-out data: status counts and metadata only.
- 2026-11-27 | split | split_v1 proposed: train 2008-2014, validation 2015-2016, held-out 2017-2018, keyed on study_first_submitted_date, snapshot 2026-11-01, cohort_v1 | chosen from three layouts on per-band n, resolved share and COVID exposure (docs/data_audit.md). Held-out data: status counts by year and metadata measures only; no feature-by-label analysis on any band.
- 2026-11-27 | data | AACT snapshot pinned to the 2026-11-01 monthly archive; snapshot folders use AACT's YYYYMMDD form | one snapshot for the whole project; folder name matches the archive file name.

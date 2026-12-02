"""Per-trial flags for the held-out sensitivities and strata (held-out and drift_dev trials).

`heldout_flags_v<N>.parquet` (named after the feature version; v2 reads archive view v3),
one row per trial matched for the archive view (keyed on
`nct_id`, a side table: the cohort table is never changed):

- `has_archive_view`: the trial is in the archive view (5 trials have no archive in range).
- `delayed_posting`, `archives_skipped`: from the match (matching v3).
- `far_copy`: delayed posting (registration to first posting over 60 days) or a moved
  archive (`archives_skipped > 0`). The archive copy is far from registration, so a
  held-out sensitivity excludes every flagged trial (settled 2026-12-01).
- `archive_filter_pass`: whether the trial's archive record passes the cohort filter
  (study type, phase, coarse lead sponsor class), via `cohort_drift.view_values` and
  `filter_passes`. Null without an archive view. A held-out sensitivity scores only
  trials that pass (settled 2026-12-01).
- `covid_exposed`: the as-registered planned run, archive-view start date to primary
  completion date, overlaps 2020-03-01 to 2021-12-31 (both inclusive). Null without an
  archive view or when either date is missing. Held-out results are stratified on it.

Held-out rule. Building these flags is feature construction. For held-out trials only
coverage counts are reported (how many trials have each flag computed), never how many
are flagged; drift_dev splits may be reported.
"""

from __future__ import annotations

import pandas as pd

from trial_termination_risk.archives.cohort_drift import filter_passes, view_values
from trial_termination_risk.audit.metrics import COVID_END, COVID_START
from trial_termination_risk.data.cohort import CohortConfig

FLAG_COLUMNS = ("nct_id", "role", "has_archive_view", "delayed_posting", "archives_skipped", "far_copy",
                "archive_filter_pass", "covid_exposed", "archive_view_version", "match_version")


def covid_overlap(start: pd.Series, primary_completion: pd.Series) -> pd.Series:
    """True when [start, primary completion] overlaps the COVID window; null if either date is missing."""
    s, e = pd.to_datetime(start), pd.to_datetime(primary_completion)
    out = (s <= COVID_END) & (e >= COVID_START)
    return out.astype("boolean").mask(s.isna() | e.isna())


def build_flags(tables: dict[str, pd.DataFrame], coverage: pd.DataFrame, match: pd.DataFrame,
                cohort: CohortConfig, view_version: str) -> pd.DataFrame:
    """The flags table from the archive view, its coverage and the match it follows."""
    cov = coverage.set_index("nct_id")
    ids = pd.Index(sorted(cov.index), name="nct_id")
    m = match.set_index("nct_id").reindex(ids)
    in_view = (cov.loc[ids, "status"] == "extracted").to_numpy()
    view_ids = list(ids[in_view])

    passes = filter_passes(view_values(tables, view_ids), cohort)["passes"].reindex(ids).astype("boolean")
    s = tables["studies"].drop_duplicates("nct_id").set_index("nct_id").reindex(ids)
    covid = covid_overlap(s["start_date"], s["primary_completion_date"])

    delayed = cov.loc[ids, "delayed_posting"].astype("boolean")
    skipped = m["archives_skipped"].astype("Int64")
    far = (delayed.fillna(False) | (skipped.fillna(0) > 0)).astype(bool)
    out = pd.DataFrame({
        "nct_id": ids.astype("string"),
        "role": cov.loc[ids, "role"].astype("string").to_numpy(),
        "has_archive_view": in_view,
        "delayed_posting": delayed.to_numpy(),
        "archives_skipped": skipped.to_numpy(),
        "far_copy": far.to_numpy(),
        "archive_filter_pass": passes.mask(~in_view).to_numpy(),
        "covid_exposed": covid.mask(~in_view).to_numpy(),
        "archive_view_version": pd.Series(view_version, index=ids, dtype="string").to_numpy(),
        "match_version": cov.loc[ids, "match_version"].astype("string").to_numpy(),
    })
    return out.astype({"nct_id": "string", "role": "string", "archive_view_version": "string",
                       "match_version": "string", "delayed_posting": "boolean", "archive_filter_pass": "boolean",
                       "covid_exposed": "boolean", "archives_skipped": "Int64"})


def validate_flags(flags: pd.DataFrame) -> list[str]:
    """Structural checks: columns, unique trials, nulls only where the rule allows them."""
    problems = []
    if tuple(flags.columns) != FLAG_COLUMNS:
        return [f"columns are {list(flags.columns)}, expected {list(FLAG_COLUMNS)}"]
    if flags["nct_id"].duplicated().any():
        problems.append("nct_id not unique")
    if not set(flags["role"]) <= {"heldout", "drift_dev"}:
        problems.append("roles outside heldout and drift_dev")
    no_view = ~flags["has_archive_view"]
    if flags.loc[no_view, "archive_filter_pass"].notna().any() or flags.loc[no_view, "covid_exposed"].notna().any():
        problems.append("flags computed for trials without an archive view")
    if flags.loc[~no_view, "archive_filter_pass"].isna().any():
        problems.append("archive_filter_pass missing for a trial in the view")
    if flags["far_copy"].isna().any():
        problems.append("far_copy has nulls")
    return problems


def coverage_counts(flags: pd.DataFrame) -> pd.DataFrame:
    """Per role: trials, and how many have each flag computed (non-null). No flagged counts."""
    g = flags.groupby("role")
    out = pd.DataFrame({
        "trials": g.size(),
        "has_archive_view": g["has_archive_view"].sum(),
        "far_copy computed": g["far_copy"].count(),
        "archive_filter_pass computed": g["archive_filter_pass"].count(),
        "covid_exposed computed": g["covid_exposed"].count(),
    })
    return out.astype(int)


def drift_dev_splits(flags: pd.DataFrame) -> pd.DataFrame:
    """How many drift_dev trials are flagged (never computed for held-out)."""
    dev = flags[flags["role"] == "drift_dev"]
    rows = {}
    for c in ("far_copy", "delayed_posting", "archive_filter_pass", "covid_exposed"):
        v = dev[c]
        rows[c] = {"true": int((v == True).sum()), "false": int((v == False).sum()),
                   "null": int(v.isna().sum())}
    return pd.DataFrame(rows).T

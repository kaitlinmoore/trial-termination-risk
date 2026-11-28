"""Build the cohort table: one row per cohort trial, with labels and each trial's role.

Usage:
    uv run python -m trial_termination_risk.data.cohort_table [--snapshot YYYY-MM-DD]

Reads the pinned AACT snapshot in place, applies the cohort rule (`configs/cohort_v1.yaml`)
and the split (`configs/split_v1.json`), checks the result against the schema contract
(`schema.py`) and writes `DATA_DIR/derived/cohort_table_v1_<YYYYMMDD>.parquet`. Nothing is
written if the contract fails.

Coverage. The table holds every trial that passes the cohort filters and is registered
in any year the split gives a role: the RQ1 window (2008-2018, the three modeling bands)
plus the development year 2019 (`drift_dev`). The cohort rule's upper bound still defines
the RQ1 window; the table extends past it only as far as the split's development range,
and `rq1_eligible` keeps those rows out of modeling.

Held-out rule. The build prints counts by role and status, and how many trials per role
are RQ1-eligible (a status count). It computes nothing else that depends on the label.
"""

from __future__ import annotations

import argparse
import dataclasses
from datetime import date
from pathlib import Path

import pandas as pd

from trial_termination_risk.data import aact
from trial_termination_risk.data.cohort import (
    CohortConfig,
    canonical,
    canonical_phase,
    canonical_status,
    filter_cohort,
    load_cohort_config,
)
from trial_termination_risk.data.schema import TABLE_NAME, coerce, report, validate
from trial_termination_risk.data.split import (
    MODELING_BANDS,
    ROLES,
    SplitConfig,
    assign_roles,
    load_split,
)
from trial_termination_risk.paths import derived_dir


def cohort_table_path(snapshot: str) -> Path:
    """Where the cohort table for a snapshot date (YYYY-MM-DD) is written and read."""
    return derived_dir() / f"{TABLE_NAME}_{snapshot.replace('-', '')}.parquet"


def check_configs(cohort: CohortConfig, split: SplitConfig, snapshot: str) -> list[str]:
    """Ways the cohort rule, the split and the snapshot disagree with each other.

    The cohort window and the modeling bands are set in two files; this catches one
    being changed without the other. The window must start on 1 January of the first
    train year and end (exclusive) on 1 January after the last held-out year.
    """
    problems = []
    if cohort.labels is None:
        problems.append(f"cohort config {cohort.version} has no label rule")
    if split.key_field != cohort.registration_date_field:
        problems.append("split and cohort rule key on different date fields")
    if cohort.registered_on_or_after != date(split.bands[0].first_year, 1, 1):
        problems.append("cohort window does not start where the first band starts")
    if cohort.registered_before != date(split.bands[-1].last_year + 1, 1, 1):
        problems.append("cohort window does not end where the last modeling band ends")
    if split.cohort_config and split.cohort_config != cohort.version:
        problems.append(f"split was set on {split.cohort_config}, not {cohort.version}")
    if split.snapshot_date and split.snapshot_date != snapshot:
        problems.append(f"split was set on snapshot {split.snapshot_date}, not {snapshot}")
    return problems


def build_cohort_table(
    candidates: pd.DataFrame, cohort: CohortConfig, split: SplitConfig, snapshot: str
) -> pd.DataFrame:
    """The cohort table from `aact.cohort_candidates` rows (one per trial).

    Filters with the cohort rule, its upper bound moved to the end of the split's last
    role year so the development year is kept; assigns role, labels and the exclusion
    reason; casts to the contract's dtypes. Raises if the configs disagree or a cohort
    trial has a status the label rule doesn't cover (a new AACT status needs a decision,
    not a default).
    """
    problems = check_configs(cohort, split, snapshot)
    if problems:
        raise ValueError("config mismatch: " + "; ".join(problems))
    rule = cohort.labels
    table_window = dataclasses.replace(cohort, registered_before=date(split.last_year + 1, 1, 1))
    kept = filter_cohort(candidates, table_window)

    status = kept["overall_status"].map(canonical_status)
    uncovered = sorted(set(status.dropna()) - rule.known_statuses) + (["<missing>"] if status.isna().any() else [])
    if uncovered:
        raise ValueError(f"statuses not covered by the label rule: {uncovered}")

    reg = pd.to_datetime(kept[cohort.registration_date_field])
    role = assign_roles(kept, split)
    label = status.map(rule.label)
    out = pd.DataFrame(
        {
            "nct_id": kept["nct_id"],
            "study_first_submitted_date": reg,
            "registration_year": reg.dt.year,
            "study_first_posted_date": pd.to_datetime(kept["study_first_posted_date"]),
            "role": role,
            "overall_status": status,
            "label": label,
            "label_unknown_as_terminated": status.map(rule.sensitivity_label),
            "exclusion_reason": status.map(rule.exclusion_reason),
            "rq1_eligible": role.isin(MODELING_BANDS) & label.notna(),
            "phase": kept["phase"].map(canonical_phase),
            "lead_sponsor_class": kept["lead_sponsor_class"].map(canonical),
            "lead_sponsor_name": kept["lead_sponsor_name"],
            "snapshot_date": pd.Timestamp(snapshot),
            "cohort_version": cohort.version,
            "split_version": split.version,
        }
    )
    return coerce(out.sort_values("nct_id").reset_index(drop=True))


def summary(table: pd.DataFrame) -> str:
    """Counts by role and status, and RQ1-eligible trials per role. Status counts only."""
    roles = [r for r in ROLES if r in set(table["role"])]
    by_status = pd.crosstab(table["overall_status"], table["role"]).reindex(columns=roles, fill_value=0)
    by_status.loc["total"] = by_status.sum()
    eligible = table.groupby("role")["rq1_eligible"].sum().reindex(roles, fill_value=0)
    return (
        f"Cohort table: {len(table)} trials\n\nTrials by status and role\n{by_status.to_string()}\n\n"
        f"RQ1-eligible (completed or terminated, modeling bands only)\n{eligible.to_string()}"
    )


def load_cohort_table(snapshot: str) -> pd.DataFrame:
    """Read the built cohort table and check it against the contract before returning it."""
    table = pd.read_parquet(cohort_table_path(snapshot))
    problems = validate(table)
    if problems:
        raise ValueError("cohort table breaks the schema contract: " + "; ".join(problems))
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the cohort table from the pinned AACT snapshot.")
    parser.add_argument("--snapshot", help="snapshot date, YYYY-MM-DD (default: the split's snapshot)")
    args = parser.parse_args()
    cohort, split = load_cohort_config(), load_split()
    snapshot = args.snapshot or split.snapshot_date
    con = aact.connect(aact.snapshot_path(snapshot), tables=["studies", "sponsors"])
    table = build_cohort_table(aact.cohort_candidates(con), cohort, split, snapshot)

    problems = validate(table, cohort, split)
    if problems:
        raise SystemExit("cohort table breaks the schema contract; nothing written:\n- " + "\n- ".join(problems))
    dest = cohort_table_path(snapshot)
    dest.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(dest, index=False)

    print(summary(table))
    print("\nReported, not fatal:", ", ".join(f"{k} = {v}" for k, v in report(table).items()))
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()

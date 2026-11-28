"""Availability check for an external record-history deposit: how much of it is in our cohort.

Reads only trial identifiers and version metadata (counts, version numbers, field names)
from the deposit, never its text fields, and joins the identifiers to the cohort's
registration years. The deposit is not used as features or in any analysis here; this
answers whether it could cover part of the cohort, which feeds the history-coverage
decision.

Usage:
    uv run python -m trial_termination_risk.audit.external_overlap --snapshot YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

from trial_termination_risk.paths import data_dir, derived_dir

DEPOSIT = Path("external") / "kullman2026" / "unpacked" / "deposit" / "slips_versions.json.gz"


def deposit_index(path: Path) -> pd.DataFrame:
    """One row per deposit trial: nct_id, number of versions, whether version 0 is present."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        trials = json.load(fh)["trials"]
    rows = []
    for nct, rec in trials.items():
        nums = [v["v"] for v in rec["versions"]]
        rows.append({"nct_id": nct, "n_versions": len(nums), "has_v0": 0 in nums})
    return pd.DataFrame(rows)


def overlap_by_year(cohort: pd.DataFrame, deposit: pd.DataFrame) -> pd.DataFrame:
    """Per registration year: cohort size, deposit trials in the cohort, and coverage share."""
    merged = cohort.merge(deposit[["nct_id"]].assign(in_deposit=True), on="nct_id", how="left")
    merged["in_deposit"] = merged["in_deposit"].fillna(False).astype(bool)
    g = merged.groupby("reg_year")
    return pd.DataFrame({"cohort_n": g.size(), "in_deposit": g["in_deposit"].sum(),
                         "share_of_cohort": g["in_deposit"].mean()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--cohort-version", default="cohort_v1")
    args = parser.parse_args()
    # Written by run_audit: cohort ids with registration dates and years.
    cohort = pd.read_csv(derived_dir() / f"{args.cohort_version}_{args.snapshot}.csv")
    deposit = deposit_index(data_dir() / DEPOSIT)
    table = overlap_by_year(cohort, deposit)
    print(table.to_string())
    print(f"deposit trials: {len(deposit)}; in cohort: {int(table['in_deposit'].sum())}; "
          f"not in cohort: {len(deposit) - int(table['in_deposit'].sum())}")


if __name__ == "__main__":
    main()

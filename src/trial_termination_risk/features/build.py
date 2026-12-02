"""Build the RQ1 feature tables (latest record and archive view) and the held-out flags.

Usage:
    uv run python -m trial_termination_risk.features.build

Writes to `DATA_DIR/derived/`, nothing written unless every table passes its contract.
File names carry the dictionary's version (now v2; the v1 files are kept on disk):

- `features_latest_v2.parquet`: every cohort-table trial (all roles), from the latest
  record in the pinned snapshot;
- `features_archive_v2.parquet`: the held-out and drift_dev trials in archive view v3;
- `heldout_flags_v2.parquet`: far-copy, archive-filter and COVID flags (`flags.py`),
  the same rules as v1, read from archive view v3;
- `sponsor_keys_v2.parquet`: per cohort trial, the sponsor key its history used (for
  auditing the alias file; holds no outcome).

How each source rule is met:
- `view` columns: the same group functions (`groups.py`) run on each view's tables. The
  latest view is read from the snapshot through the archive extraction code
  (`drift.latest_tables`), so both views have one layout and one vocabulary.
- `latest_always` (therapeutic area): the latest record's browse terms, for both tables.
- `point_in_time` (sponsor history): computed once per trial (`sponsor_history.py`) and
  copied into both tables.

Held-out rule. This is feature construction for held-out trials. The script prints row
counts per role and table, and flag coverage counts; no feature value, distribution or
label is summarized. Descriptive checks run separately (`checks.py`) and never read
held-out rows.
"""

from __future__ import annotations

import argparse

import pandas as pd

from trial_termination_risk.archives.catalog import current_match_table, md
from trial_termination_risk.archives.drift import latest_tables
from trial_termination_risk.archives.view import VIEW_NAME, load_archive_view
from trial_termination_risk.data import aact
from trial_termination_risk.data.cohort import load_cohort_config
from trial_termination_risk.data.cohort_table import load_cohort_table
from trial_termination_risk.data.split import load_split
from trial_termination_risk.features import flags as flag_mod
from trial_termination_risk.features import schema
from trial_termination_risk.features.dictionary import Dictionary, load_dictionary
from trial_termination_risk.features.groups import VIEW_GROUPS, therapeutic_area
from trial_termination_risk.features.sponsor_history import (
    load_aliases,
    population,
    prior_history,
)
from trial_termination_risk.paths import derived_dir

HISTORY_COLUMNS = ("sponsor_prior_registered", "sponsor_prior_resolved", "sponsor_prior_termination_rate")


def table_path(name: str):
    return derived_dir() / f"{name}.parquet"


def _suffix(d: Dictionary) -> str:
    return d.version.split("_")[-1]


def latest_path(d: Dictionary):
    return table_path(f"features_latest_{_suffix(d)}")


def archive_path(d: Dictionary):
    return table_path(f"features_archive_{_suffix(d)}")


def flags_name(d: Dictionary) -> str:
    """Held-out flags built alongside a feature version (v1: view v2; v2: view v3)."""
    return f"heldout_flags_{_suffix(d)}"


def sponsor_keys_name(d: Dictionary) -> str:
    return f"sponsor_keys_{_suffix(d)}"


def view_features(tables: dict[str, pd.DataFrame], ids, browse_latest: pd.DataFrame, history: pd.DataFrame,
                  d: Dictionary, view: str, snapshot: str, archive_view_version: str | None = None,
                  match_version: str | None = None) -> pd.DataFrame:
    """One feature table: every group on `tables`, therapeutic area from `browse_latest`, history copied in."""
    idx = pd.Index(sorted(set(ids)), name="nct_id")
    parts = [fn(tables, idx, d) for fn in VIEW_GROUPS.values()]
    parts.append(therapeutic_area(browse_latest, idx, d))
    missing_history = idx.difference(history.index)
    if len(missing_history):
        raise ValueError(f"{len(missing_history)} trials have no sponsor history row")
    parts.append(history.loc[idx, list(HISTORY_COLUMNS)])
    feats = pd.concat(parts, axis=1)
    meta = pd.DataFrame({
        "nct_id": idx,
        "view": view,
        "feature_version": d.version,
        "snapshot_date": pd.Timestamp(snapshot),
        "archive_view_version": archive_view_version,
        "match_version": match_version,
    }, index=idx)
    out = pd.concat([meta, feats], axis=1).reset_index(drop=True)
    return schema.coerce(out[schema.expected_columns(d)], d)


def sponsor_history_table(cohort: pd.DataFrame, snapshot: str, d: Dictionary) -> pd.DataFrame:
    """Point-in-time sponsor history for every cohort trial, over the snapshot's population."""
    con = aact.connect(aact.snapshot_path(snapshot), tables=["studies", "sponsors"])
    pop = population(aact.cohort_candidates(con), load_cohort_config())
    pseudo = float(d.raw["sponsor_history"]["smoothing"]["pseudo_trials"])
    # v1 has no buffer setting: its rule is "resolved strictly before registration" (1 day).
    buffer_days = int(d.raw["sponsor_history"].get("resolution_buffer_days", 1))
    targets = cohort[["nct_id", "study_first_submitted_date", "lead_sponsor_name"]]
    return prior_history(targets, pop, load_aliases(), pseudo, buffer_days)


def counts_by_role(table: pd.DataFrame, cohort: pd.DataFrame) -> pd.Series:
    roles = cohort.set_index("nct_id")["role"]
    return table["nct_id"].map(roles).value_counts().rename("trials")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RQ1 feature tables and held-out flags.")
    parser.add_argument("--snapshot", help="pinned snapshot date (default: the split's)")
    args = parser.parse_args()
    snapshot = args.snapshot or load_split().snapshot_date
    d = load_dictionary()
    cohort = load_cohort_table(snapshot)
    ids = list(cohort["nct_id"])

    print(f"Reading the latest record for {len(ids)} cohort trials ...", flush=True)
    latest = latest_tables(snapshot, ids)
    print("Computing sponsor history ...", flush=True)
    history = sponsor_history_table(cohort, snapshot, d)
    archive, cov = load_archive_view()
    match_version = current_match_table()
    view_ids = list(cov.loc[cov["status"] == "extracted", "nct_id"])

    print("Building features ...", flush=True)
    feat_latest = view_features(latest, ids, latest["browse_conditions"], history, d, "latest", snapshot)
    feat_archive = view_features(archive, view_ids, latest["browse_conditions"], history, d, "archive", snapshot,
                                 VIEW_NAME, match_version)
    problems = (
        [f"latest: {p}" for p in schema.validate(feat_latest, d, "latest")]
        + [f"archive: {p}" for p in schema.validate(feat_archive, d, "archive")]
        + [f"pair: {p}" for p in schema.validate_pair(feat_latest, feat_archive, d)]
    )
    if set(feat_archive["nct_id"]) != set(view_ids):
        problems.append("archive table does not cover exactly the trials in the archive view")

    match = pd.read_parquet(derived_dir() / f"{match_version}.parquet")
    flags = flag_mod.build_flags(archive, cov, match, load_cohort_config(), VIEW_NAME)
    problems += [f"flags: {p}" for p in flag_mod.validate_flags(flags)]
    if problems:
        raise SystemExit("feature tables break the contract; nothing written:\n- " + "\n- ".join(problems))

    derived_dir().mkdir(parents=True, exist_ok=True)
    feat_latest.to_parquet(latest_path(d), index=False)
    feat_archive.to_parquet(archive_path(d), index=False)
    flags.to_parquet(table_path(flags_name(d)), index=False)
    keys = history[["sponsor_key"]].reset_index()
    keys.to_parquet(table_path(sponsor_keys_name(d)), index=False)

    rows = pd.DataFrame({"latest": counts_by_role(feat_latest, cohort),
                         "archive": counts_by_role(feat_archive, cohort)}).fillna(0).astype(int)
    rows.index.name = "role"
    print("\nRows per role\n" + md(rows))
    print("\nFlag coverage (trials with each flag computed)\n" + md(flag_mod.coverage_counts(flags)))
    print(f"\nWrote {latest_path(d)}, {archive_path(d)}, {table_path(flags_name(d))}, "
          f"{table_path(sponsor_keys_name(d))}")


if __name__ == "__main__":
    main()

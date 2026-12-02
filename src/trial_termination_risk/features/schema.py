"""Schema contract for the feature tables: columns, dtypes, allowed values and invariants.

Two tables share one layout, keyed on `nct_id`, one row per trial:

- `features_latest_v<N>.parquet`: every cohort-table trial, built from the latest record;
- `features_archive_v<N>.parquet`: the held-out and drift_dev trials in the archive view.

Their columns are the metadata columns below followed by the dictionary's feature
columns (`configs/features_v2.yaml`, read through `dictionary.py`), in dictionary order.
The version is the dictionary's (`feature_version`, now `features_v2`); a table built
under another dictionary fails the contract.
The models and the eligibility work (RQ2) rely on this contract, not on how
the tables were built, so a change here or in the dictionary is an interface change and
is logged in docs/changelog.md.

`validate(df, d, view)` checks one table; `validate_pair(latest, archive, d)` checks
what holds across the two: the archive table's trials are a subset of the latest
table's, and every `latest_always` and `point_in_time` column is identical for the same
trial in both. Neither table may hold a label, a status or `why_stopped`: the feature
tables are joined to the cohort table on `nct_id` when labels are needed.
"""

from __future__ import annotations

import re

import pandas as pd

from trial_termination_risk.features.dictionary import Dictionary, Feature

VIEWS = ("latest", "archive")
# Metadata columns (name, kind, nullable). The archive view and match versions are null
# in the latest table, which reads no archive.
META_COLUMNS: tuple[tuple[str, str, bool], ...] = (
    ("nct_id", "string", False),
    ("view", "string", False),
    ("feature_version", "string", False),
    ("snapshot_date", "date", False),
    ("archive_view_version", "string", True),
    ("match_version", "string", True),
)
META_NAMES = tuple(c for c, _, _ in META_COLUMNS)
# No column may be, or contain, any of these: outcomes are joined from the cohort table.
FORBIDDEN = re.compile(r"label|status|why_stopped|exclusion_reason|rq1_eligible|terminat(?!ion_rate)", re.IGNORECASE)


def expected_columns(d: Dictionary) -> list[str]:
    return [*META_NAMES, *d.columns]


def nullable(f: Feature) -> bool:
    """Whether a feature's column may hold nulls, from its missing-value rule."""
    return f.missing in ("null", "indicator")


def coerce(df: pd.DataFrame, d: Dictionary) -> pd.DataFrame:
    """Cast a frame with the contract's columns to the contract's dtypes, in contract order."""
    out = df.copy()
    kinds = {c: k for c, k, _ in META_COLUMNS}
    for c, f in d.column_feature().items():
        kinds[c] = {"category": "string", "multi_hot": "boolean", "boolean": "boolean",
                    "integer": "integer", "float": "float"}[f.type]
    for c, k in kinds.items():
        if c not in out:
            continue
        if k == "string":
            out[c] = out[c].astype("string")
        elif k == "date":
            out[c] = pd.to_datetime(out[c])
        elif k == "integer":
            out[c] = pd.to_numeric(out[c]).astype("Int64")
        elif k == "float":
            out[c] = pd.to_numeric(out[c]).astype("Float64")
        elif k == "boolean":
            s = out[c]
            out[c] = s.astype("bool") if not s.isna().any() else s.astype("boolean")
    ordered = [c for c in expected_columns(d) if c in out] + [c for c in out if c not in expected_columns(d)]
    return out[ordered].reset_index(drop=True)


def _kind_ok(s: pd.Series, kind: str) -> bool:
    t = pd.api.types
    return {
        "string": lambda x: t.is_string_dtype(x) and not t.is_object_dtype(x),
        "date": t.is_datetime64_any_dtype,
        "integer": t.is_integer_dtype,
        "float": t.is_float_dtype,
        "boolean": t.is_bool_dtype,
    }[kind](s)


def validate(df: pd.DataFrame, d: Dictionary, view: str) -> list[str]:
    """Every way one feature table breaks the contract (empty list if none)."""
    problems: list[str] = []
    if view not in VIEWS:
        return [f"unknown view {view!r}"]
    forbidden = [c for c in df.columns if FORBIDDEN.search(c)]
    if forbidden:
        problems.append(f"label, status or why_stopped columns present: {forbidden}")
    want = expected_columns(d)
    if list(df.columns) != want:
        missing = [c for c in want if c not in df]
        extra = [c for c in df if c not in want]
        problems.append(f"columns differ from the contract: missing {missing}, unexpected {extra}"
                        if missing or extra else "columns are not in contract order")
        return problems

    for c, kind, can_be_null in META_COLUMNS:
        if not _kind_ok(df[c], kind):
            problems.append(f"{c}: dtype {df[c].dtype} is not {kind}")
        elif not can_be_null and df[c].isna().any():
            problems.append(f"{c}: null values")
    for c in ("view", "feature_version", "snapshot_date", "archive_view_version", "match_version"):
        if len(df) and df[c].nunique(dropna=False) != 1:
            problems.append(f"{c} is not constant")
    if len(df) and set(df["view"].dropna()) != {view}:
        problems.append(f"view column is not {view!r}")
    if len(df) and set(df["feature_version"].dropna()) != {d.version}:
        problems.append(f"feature_version is not {d.version}")
    if view == "archive" and df["archive_view_version"].isna().any():
        problems.append("archive table without archive_view_version")
    if view == "latest" and df["archive_view_version"].notna().any():
        problems.append("latest table carries an archive_view_version")
    if df["nct_id"].duplicated().any():
        problems.append(f"nct_id not unique: {int(df['nct_id'].duplicated().sum())} duplicates")

    for c, f in d.column_feature().items():
        s = df[c]
        kind = {"category": "string", "multi_hot": "boolean", "boolean": "boolean",
                "integer": "integer", "float": "float"}[f.type]
        if not _kind_ok(s, kind):
            problems.append(f"{c}: dtype {s.dtype} is not {kind}")
            continue
        if not nullable(f) and s.isna().any():
            problems.append(f"{c}: {int(s.isna().sum())} nulls under missing rule {f.missing}")
        if f.type == "category":
            bad = sorted(set(s.dropna()) - set(f.values))
            if bad:
                problems.append(f"{c}: values not allowed: {bad[:10]}")
        if f.type in ("integer", "float"):
            lo, hi = f.range
            v = s.dropna().astype(float)
            if lo is not None and (v < lo).any():
                problems.append(f"{c}: values below {lo}")
            if hi is not None and (v > hi).any():
                problems.append(f"{c}: values above {hi}")
        if f.missing == "indicator":
            flag = df[f.indicator].astype(bool)
            if (s.isna() != flag).any():
                problems.append(f"{c}: null exactly when {f.indicator} is true, broken in "
                                f"{int((s.isna() != flag).sum())} rows")
    return problems


def _same(a: pd.Series, b: pd.Series) -> pd.Series:
    """Elementwise equality where null equals null."""
    both_null = a.isna() & b.isna()
    eq = (a.astype(object) == b.astype(object)) & a.notna() & b.notna()
    return both_null | eq


def validate_pair(latest: pd.DataFrame, archive: pd.DataFrame, d: Dictionary) -> list[str]:
    """What must hold across the two tables (each assumed valid on its own)."""
    problems = []
    lat = latest.set_index("nct_id")
    arc = archive.set_index("nct_id")
    outside = arc.index.difference(lat.index)
    if len(outside):
        problems.append(f"{len(outside)} archive trials are not in the latest table")
    shared = arc.index.intersection(lat.index)
    for c, f in d.column_feature().items():
        if f.source == "view":
            continue
        differ = ~_same(lat.loc[shared, c], arc.loc[shared, c])
        if differ.any():
            problems.append(f"{c} ({f.source}) differs between views for {int(differ.sum())} trials")
    if lat["snapshot_date"].iloc[:1].tolist() != arc["snapshot_date"].iloc[:1].tolist() and len(lat) and len(arc):
        problems.append("the two tables were built on different snapshots")
    return problems

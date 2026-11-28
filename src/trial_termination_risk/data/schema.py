"""Schema contract for the cohort table: columns, dtypes, allowed values and invariants.

The cohort table (one row per cohort trial, built by `cohort_table.py`) is what every
later step reads: archive ingestion, features, models and the termination-reason work.
This module is the contract between them. Consumers rely on the columns and invariants
here, not on how the table was built, so a change to this file is a change to the
interface and is logged in docs/changelog.md.

`validate(df)` returns a list of violations (empty when the table meets the contract).
The build refuses to write a table with violations, and `load_cohort_table` refuses to
return one. `report(df)` counts things that are odd but not wrong, such as a record
posted before it was submitted; those are reported, never fatal.

Allowed values for role, status, phase and sponsor class come from the approved
configs (`configs/cohort_v1.yaml`, `configs/split_v1.json`), so the contract follows the
rule it was built under instead of repeating it.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from trial_termination_risk.data.cohort import CohortConfig, load_cohort_config
from trial_termination_risk.data.split import (
    MODELING_BANDS,
    ROLES,
    SplitConfig,
    assign_role,
    load_split,
)

# Name of the table and of its schema version; it is also the stem of the parquet file.
TABLE_NAME = "cohort_table_v1"


@dataclass(frozen=True)
class Column:
    """One contract column.

    `kind` is the logical type, checked loosely enough to survive a parquet round trip
    (any datetime unit counts as a date, any integer width as an integer):
    string, date, integer, label (nullable integer 0/1) or boolean.
    `allowed` names a value set resolved from the configs at validation time.
    """

    name: str
    kind: str
    nullable: bool
    allowed: str | None = None
    doc: str = ""


COLUMNS: tuple[Column, ...] = (
    Column("nct_id", "string", False, doc="ClinicalTrials.gov identifier; unique"),
    Column("study_first_submitted_date", "date", False, doc="registration date; keys the window and split"),
    Column("registration_year", "integer", False, doc="year of study_first_submitted_date"),
    Column("study_first_posted_date", "date", False, doc="first public posting; matches trials to monthly archives"),
    Column("role", "string", False, "roles", "train, validation, heldout or drift_dev"),
    Column("overall_status", "string", False, "statuses", "canonical status in the pinned snapshot"),
    Column("label", "label", True, doc="1 terminated, 0 completed, null otherwise"),
    Column("label_unknown_as_terminated", "label", True, doc="sensitivity label: unknown status counted as 1"),
    Column("exclusion_reason", "string", True, "exclusion_reasons", "why label is null; null when labeled"),
    Column("rq1_eligible", "boolean", False, doc="in a modeling band and labeled"),
    Column("phase", "string", False, "phases", "canonical phase (latest record)"),
    Column("lead_sponsor_class", "string", False, "sponsor_classes", "canonical lead sponsor class (latest record)"),
    Column("lead_sponsor_name", "string", False, doc="raw lead sponsor name (latest record)"),
    Column("snapshot_date", "date", False, doc="pinned AACT snapshot; constant"),
    Column("cohort_version", "string", False, doc="cohort rule version; constant"),
    Column("split_version", "string", False, doc="split version; constant"),
)
COLUMN_NAMES = tuple(c.name for c in COLUMNS)
CONSTANT_COLUMNS = ("snapshot_date", "cohort_version", "split_version")


def allowed_values(cohort: CohortConfig, split: SplitConfig) -> dict[str, frozenset]:
    """The value sets named by `Column.allowed`, resolved from the configs."""
    if cohort.labels is None:
        raise ValueError(f"cohort config {cohort.version} has no label rule")
    roles = frozenset(ROLES) if split.development is not None else frozenset(MODELING_BANDS)
    return {
        "roles": roles,
        "statuses": cohort.labels.known_statuses,
        "exclusion_reasons": cohort.labels.exclusion_reasons,
        "phases": cohort.phases,
        "sponsor_classes": cohort.lead_sponsor_classes,
    }


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Cast a frame with the contract's columns to the contract's dtypes.

    The build and the CSV test fixtures both go through here, so a table is checked in
    the same dtypes it is stored in. Columns are put in contract order; extra columns
    are kept at the end so that `validate` can report them.
    """
    out = df.copy()
    for col in COLUMNS:
        if col.name not in out:
            continue
        s = out[col.name]
        if col.kind == "string":
            out[col.name] = s.astype("string")
        elif col.kind == "date":
            out[col.name] = pd.to_datetime(s, errors="coerce")
        elif col.kind == "integer":
            out[col.name] = pd.to_numeric(s, errors="coerce").astype("Int64" if s.isna().any() else "int64")
        elif col.kind == "label":
            out[col.name] = pd.to_numeric(s, errors="coerce").astype("Int8")
        elif col.kind == "boolean":
            if s.dtype == object or pd.api.types.is_string_dtype(s):
                s = s.map(lambda v: {"true": True, "false": False}.get(str(v).strip().lower(), pd.NA))
            out[col.name] = s.astype("boolean" if s.isna().any() else "bool")
    ordered = [c for c in COLUMN_NAMES if c in out] + [c for c in out if c not in COLUMN_NAMES]
    return out[ordered]


def _kind_ok(series: pd.Series, kind: str) -> bool:
    t = pd.api.types
    if kind == "string":
        return t.is_string_dtype(series) and not t.is_object_dtype(series)
    if kind == "date":
        return t.is_datetime64_any_dtype(series)
    if kind in ("integer", "label"):
        return t.is_integer_dtype(series)
    if kind == "boolean":
        return t.is_bool_dtype(series)
    raise ValueError(f"unknown column kind {kind}")


def validate(
    df: pd.DataFrame, cohort: CohortConfig | None = None, split: SplitConfig | None = None
) -> list[str]:
    """Every way `df` breaks the contract, as readable messages (empty list if none).

    Checked in two stages. Structure first (columns, dtypes, nulls, allowed values);
    if that fails, the invariants are skipped, because they assume the structure.
    Invariants:
      1. nct_id is unique.
      2. label, label_unknown_as_terminated and exclusion_reason agree with
         overall_status under the cohort config's label rule.
      3. registration_year is the year of study_first_submitted_date, and role is what
         the split config assigns to that date.
      4. rq1_eligible is true exactly when role is a modeling band and label is not null.
      5. snapshot_date, cohort_version and split_version each hold one value.
    `cohort` and `split` default to the project configs.
    """
    cohort = cohort or load_cohort_config()
    split = split or load_split()
    allowed = allowed_values(cohort, split)
    problems: list[str] = []

    # Structure.
    missing = [c for c in COLUMN_NAMES if c not in df]
    extra = [c for c in df if c not in COLUMN_NAMES]
    if missing:
        problems.append(f"missing columns: {missing}")
    if extra:
        problems.append(f"unexpected columns: {extra}")
    for col in COLUMNS:
        if col.name not in df:
            continue
        s = df[col.name]
        if not _kind_ok(s, col.kind):
            problems.append(f"{col.name}: dtype {s.dtype} is not {col.kind}")
            continue
        if not col.nullable and s.isna().any():
            problems.append(f"{col.name}: {int(s.isna().sum())} null values in a non-null column")
        values = s.dropna()
        if col.kind == "label":
            bad = sorted(set(values) - {0, 1})
            if bad:
                problems.append(f"{col.name}: values outside {{0, 1}}: {bad}")
        if col.allowed:
            bad = sorted(set(values) - allowed[col.allowed])
            if bad:
                problems.append(f"{col.name}: values not allowed: {bad[:10]}")
    if problems:
        return problems

    # 1. Unique trials.
    dup = df["nct_id"].duplicated(keep=False)
    if dup.any():
        problems.append(f"nct_id not unique: {int(dup.sum())} rows share {df.loc[dup, 'nct_id'].nunique()} ids")

    # 2. Labels follow the status rule.
    rule = cohort.labels
    expected = {
        "label": df["overall_status"].map(rule.label),
        "label_unknown_as_terminated": df["overall_status"].map(rule.sensitivity_label),
        "exclusion_reason": df["overall_status"].map(rule.exclusion_reason),
    }
    for name, want in expected.items():
        mismatch = ~_same(df[name], want)
        if mismatch.any():
            problems.append(f"{name} disagrees with overall_status in {int(mismatch.sum())} rows")

    # 3. Year and role follow the registration date and the split.
    year_off = df["registration_year"] != df["study_first_submitted_date"].dt.year
    if year_off.any():
        problems.append(f"registration_year differs from the registration date in {int(year_off.sum())} rows")
    want_role = df["study_first_submitted_date"].map(lambda d: assign_role(d, split))
    role_off = ~_same(df["role"], want_role)
    if role_off.any():
        problems.append(f"role disagrees with the split for the registration date in {int(role_off.sum())} rows")

    # 4. Eligibility for RQ1.
    want_eligible = df["role"].isin(MODELING_BANDS) & df["label"].notna()
    elig_off = df["rq1_eligible"].astype(bool) != want_eligible
    if elig_off.any():
        problems.append(f"rq1_eligible disagrees with role and label in {int(elig_off.sum())} rows")

    # 5. One snapshot, one cohort rule, one split.
    for name in CONSTANT_COLUMNS:
        n = df[name].nunique(dropna=False)
        if n != 1 and len(df):
            problems.append(f"{name} is not constant: {n} distinct values")
    return problems


def _same(actual: pd.Series, expected: pd.Series) -> pd.Series:
    """Elementwise equality where null equals null (pandas == treats them as unequal)."""
    a = actual.astype(object).where(actual.notna(), None)
    e = expected.astype(object).where(expected.notna(), None)
    return pd.Series([x == y for x, y in zip(a, e)], index=actual.index)


def report(df: pd.DataFrame) -> dict[str, int]:
    """Counts of oddities that are reported, never fatal.

    posted_before_submitted: records whose first public posting predates their
    registration. The registry should not allow it; a non-zero count flags data entry
    or migration artefacts worth a look before archive matching uses the posting date.
    """
    posted_early = df["study_first_posted_date"] < df["study_first_submitted_date"]
    return {"posted_before_submitted": int(posted_early.sum())}

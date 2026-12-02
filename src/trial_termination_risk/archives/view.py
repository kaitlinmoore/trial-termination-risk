"""Archive view: each held-out and drift_dev trial's near-registration record, in the pinned forms.

Usage:
    uv run python -m trial_termination_risk.archives.view

Assembles the per-archive extractions (`extract.py`) into one table per AACT table,
keyed on `nct_id`, under `DATA_DIR/derived/archive_view_v1/`:

- `<table>.parquet` for the ten extracted tables: the columns of `extract.TABLE_COLUMNS`,
  the `<date>_month_only` flags in `studies`, and `archive_date` and `mapping_version`
  on every row. Each trial's rows come from its matched archive only.
- `coverage.parquet`: one row per matched-role trial (nct_id, role, archive_date,
  delayed_posting, status, missing_reason), saying whether the trial is in the view and,
  if not, why: no archive in range, its archive was stopped by strict mapping or not
  extracted yet, or the trial is absent from its archive.

`validate` is the view's schema check, in the manner of the cohort contract
(`data/schema.py`): exact columns in a fixed order, logical types, one row per trial in
the one-row tables, every row from the trial's matched archive, one mapping version,
and categorical values inside the canonical vocabularies. Nothing is written if it
fails, and `load_archive_view` refuses a view that fails it.

The view is its own set of tables; the cohort table is not changed. Features computed
from it carry the source tag `archive`.

Held-out rule. Building the view is feature construction. For held-out trials only
coverage counts are reported (matched, extracted, missing); no value of any field is
summarized here.
"""

from __future__ import annotations

import pandas as pd

from trial_termination_risk.archives import mapping
from trial_termination_risk.archives.catalog import MATCH_ROLES, MATCH_TABLE_V2, md
from trial_termination_risk.archives.extract import (
    DATE_COLUMNS,
    INTEGER_COLUMNS,
    STOPPED_FILE,
    TABLE_COLUMNS,
    is_current,
    needed_archives,
    trials_by_archive,
)
from trial_termination_risk.paths import DOCS_DIR, archive_dir, derived_dir

VIEW_NAME = "archive_view_v1"
ONE_ROW_TABLES = ("studies", "designs", "eligibilities", "calculated_values")
MONTH_ONLY_FLAGS = tuple(f"{c}_month_only" for c in mapping.DATE_PRECISION_COLUMNS)
COVERAGE_COLUMNS = ("nct_id", "role", "archive_date", "delayed_posting", "status", "missing_reason")
# Why a matched-role trial has no archive view.
MISSING_REASONS = ("no_archive_in_range", "archive_stopped", "archive_not_extracted", "not_in_archive")


def view_dir():
    return derived_dir() / VIEW_NAME


def view_columns(table: str) -> list[str]:
    """The fixed column layout of one view table."""
    flags = list(MONTH_ONLY_FLAGS) if table == "studies" else []
    return [*TABLE_COLUMNS[table], *flags, "archive_date", "mapping_version"]


def column_kind(column: str) -> str:
    """Logical type of a view column: date, integer, boolean or string."""
    if column in DATE_COLUMNS or column == "archive_date":
        return "date"
    if column in INTEGER_COLUMNS:
        return "integer"
    if column.endswith("_month_only"):
        return "boolean"
    return "string"


def _kind_ok(series: pd.Series, kind: str) -> bool:
    t = pd.api.types
    if series.isna().all():
        return True  # an all-NULL column (absent from an archive) passes under any type
    return {
        "date": t.is_datetime64_any_dtype,
        "integer": t.is_integer_dtype,
        "boolean": t.is_bool_dtype,
        "string": lambda s: t.is_string_dtype(s) or t.is_object_dtype(s),
    }[kind](series)


def archive_state(date: str, nct_ids: list[str]) -> str:
    """`extracted` (current), `stopped` (strict mapping) or `not_extracted`."""
    folder = archive_dir(date)
    if is_current(folder, nct_ids):
        return "extracted"
    return "stopped" if (folder / STOPPED_FILE).exists() else "not_extracted"


def assemble(match: pd.DataFrame, dates: list[str] | None = None) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The view tables and the coverage table from the extractions on disk.

    `match` is the v2 match table. Only archives whose extraction is current (this
    mapping version, this trial set) contribute rows.
    """
    by_archive = trials_by_archive(match)
    dates = dates if dates is not None else needed_archives()
    states = {d: archive_state(d, by_archive.get(d, [])) for d in dates if d in by_archive}
    parts: dict[str, list[pd.DataFrame]] = {t: [] for t in TABLE_COLUMNS}
    for d, state in states.items():
        if state != "extracted":
            continue
        folder = archive_dir(d) / "extracted"
        for t in TABLE_COLUMNS:
            parts[t].append(pd.read_parquet(folder / f"{t}.parquet"))
    tables = {}
    for t in TABLE_COLUMNS:
        cols = view_columns(t)
        frames = [f[cols] for f in parts[t] if len(f)]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame({c: pd.Series(dtype="object") for c in cols})
        tables[t] = df.sort_values("nct_id", kind="stable").reset_index(drop=True)
    return tables, coverage(match, states, set(tables["studies"]["nct_id"]))


def coverage(match: pd.DataFrame, states: dict[str, str], in_view: set[str]) -> pd.DataFrame:
    """One row per matched-role trial: whether it is in the view and, if not, why."""
    archive = match["archive_date"].dt.strftime("%Y-%m-%d")
    state = archive.map(states)
    reason = pd.Series(pd.NA, index=match.index, dtype="string")
    reason[match["archive_date"].isna()] = "no_archive_in_range"
    reason[reason.isna() & (state == "stopped")] = "archive_stopped"
    reason[reason.isna() & (state != "extracted")] = "archive_not_extracted"
    reason[reason.isna() & ~match["nct_id"].isin(in_view)] = "not_in_archive"
    out = pd.DataFrame({
        "nct_id": match["nct_id"].astype("string"),
        "role": match["role"].astype("string"),
        "archive_date": match["archive_date"],
        "delayed_posting": match["delayed_posting"].astype("boolean"),
        "status": pd.Series(["missing" if pd.notna(r) else "extracted" for r in reason], dtype="string"),
        "missing_reason": reason,
    })
    return out.sort_values("nct_id").reset_index(drop=True)


def validate(tables: dict[str, pd.DataFrame], cov: pd.DataFrame) -> list[str]:
    """Ways the view breaks its schema (empty list if none)."""
    problems: list[str] = []
    if tuple(cov.columns) != COVERAGE_COLUMNS:
        return [f"coverage columns are {list(cov.columns)}, expected {list(COVERAGE_COLUMNS)}"]
    if cov["nct_id"].duplicated().any():
        problems.append("coverage: nct_id not unique")
    if not set(cov["role"]) <= set(MATCH_ROLES):
        problems.append(f"coverage: roles outside {list(MATCH_ROLES)}")
    if not set(cov["missing_reason"].dropna()) <= set(MISSING_REASONS):
        problems.append("coverage: unknown missing_reason")
    if ((cov["status"] == "missing") != cov["missing_reason"].notna()).any():
        problems.append("coverage: status and missing_reason disagree")
    extracted = cov.loc[cov["status"] == "extracted"].set_index("nct_id")["archive_date"]

    if set(tables) != set(TABLE_COLUMNS):
        return [*problems, f"tables are {sorted(tables)}, expected {sorted(TABLE_COLUMNS)}"]
    for t, df in tables.items():
        cols = view_columns(t)
        if list(df.columns) != cols:
            problems.append(f"{t}: columns are {list(df.columns)}, expected {cols}")
            continue
        for c in cols:
            if not _kind_ok(df[c], column_kind(c)):
                problems.append(f"{t}.{c}: not a {column_kind(c)} column")
        if df["nct_id"].isna().any():
            problems.append(f"{t}: null nct_id")
        if t in ONE_ROW_TABLES and df["nct_id"].duplicated().any():
            problems.append(f"{t}: more than one row per trial")
        if not set(df["nct_id"]) <= set(extracted.index):
            problems.append(f"{t}: trials not marked extracted in coverage")
        elif len(df) and (df["archive_date"].to_numpy() != extracted.reindex(df["nct_id"]).to_numpy()).any():
            problems.append(f"{t}: rows not from the trial's matched archive")
        if len(df) and set(df["mapping_version"].dropna()) != {mapping.MAPPING_VERSION}:
            problems.append(f"{t}: mapping_version is not {mapping.MAPPING_VERSION} throughout")
        for (vt, vc), allowed in mapping.CANONICAL.items():
            if vt == t and vc in df:
                bad = set(df[vc].dropna()) - allowed
                if bad:
                    problems.append(f"{t}.{vc}: values outside the canonical vocabulary: {sorted(bad)[:5]}")
    if set(tables["studies"]["nct_id"]) != set(extracted.index):
        problems.append("studies: trials differ from those marked extracted in coverage")
    return problems


def coverage_summary(cov: pd.DataFrame) -> pd.DataFrame:
    """Counts by role: trials, matched to an archive, in the view, missing by reason, delayed posting."""
    g = cov.groupby("role")
    out = pd.DataFrame({
        "trials": g.size(),
        "matched": g["archive_date"].count(),
        "extracted": g["status"].apply(lambda s: int((s == "extracted").sum())),
        "missing": g["status"].apply(lambda s: int((s == "missing").sum())),
    })
    for r in MISSING_REASONS:
        out[f"missing: {r}"] = g["missing_reason"].apply(lambda s, r=r: int((s == r).sum()))
    out["delayed_posting"] = g["delayed_posting"].apply(lambda s: int(s.fillna(False).sum()))
    out["extracted, not delayed"] = g.apply(
        lambda d: int(((d["status"] == "extracted") & ~d["delayed_posting"].fillna(False)).sum()), include_groups=False)
    out.loc["total"] = out.sum()
    return out


def report(tables: dict[str, pd.DataFrame], cov: pd.DataFrame, states: dict[str, str]) -> str:
    rows = pd.DataFrame({t: {"rows": len(df), "trials": int(df["nct_id"].nunique())} for t, df in tables.items()}).T
    state_counts = pd.Series(states).value_counts().rename_axis("archive state").rename("archives")
    return "\n".join([
        "# Archive view coverage (generated)\n",
        (f"Generated by `trial_termination_risk.archives.view`; do not edit by hand. View `{VIEW_NAME}` "
         f"(mapping {mapping.MAPPING_VERSION}, match `{MATCH_TABLE_V2}`). Coverage counts only: no field value is "
         "summarized, and held-out trials appear only in these counts.\n"),
        "## Needed archives by extraction state\n\n" + md(state_counts.to_frame()) + "\n",
        "## Coverage by role\n\n" + md(coverage_summary(cov)) + "\n",
        "## Rows per view table\n\n" + md(rows) + "\n",
    ])


def write_view(tables: dict[str, pd.DataFrame], cov: pd.DataFrame) -> None:
    dest = view_dir()
    dest.mkdir(parents=True, exist_ok=True)
    for t, df in tables.items():
        df.to_parquet(dest / f"{t}.parquet", index=False)
    cov.to_parquet(dest / "coverage.parquet", index=False)


def load_archive_view() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The archive view tables and coverage, checked against the schema."""
    dest = view_dir()
    tables = {t: pd.read_parquet(dest / f"{t}.parquet") for t in TABLE_COLUMNS}
    cov = pd.read_parquet(dest / "coverage.parquet")
    problems = validate(tables, cov)
    if problems:
        raise ValueError("archive view breaks its schema:\n- " + "\n- ".join(problems))
    return tables, cov


def main() -> None:
    match = pd.read_parquet(derived_dir() / f"{MATCH_TABLE_V2}.parquet")
    dates = needed_archives()
    tables, cov = assemble(match, dates)
    by_archive = trials_by_archive(match)
    states = {d: archive_state(d, by_archive.get(d, [])) for d in dates if d in by_archive}
    problems = validate(tables, cov)
    if problems:
        raise SystemExit("archive view breaks its schema; nothing written:\n- " + "\n- ".join(problems))
    write_view(tables, cov)
    text = report(tables, cov, states)
    (DOCS_DIR / "archive_view.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"\nWrote {view_dir()} and {DOCS_DIR / 'archive_view.md'}")


if __name__ == "__main__":
    main()

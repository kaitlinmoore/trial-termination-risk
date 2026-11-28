"""Extract matched cohort trials' rows from one AACT monthly archive into parquet.

Usage:
    uv run python -m trial_termination_risk.archives.extract --archive YYYY-MM-DD

For the cohort trials whose first archive (`archive_match_v1`) is the given archive,
reads their rows from the tables the archive view needs, keeps the columns listed in
TABLE_COLUMNS, maps them to the pinned snapshot's canonical names and values
(`archives/mapping.py`, strict: an unmapped value stops the run), and writes one
parquet file per table to `DATA_DIR/archives/<YYYYMMDD>/extracted/`. Every output row
carries `archive_date` and `mapping_version`.

This is the archive view the feature builder reads. It holds as-archived values only;
features computed from it carry the source tag `archive`.

Held-out rule. Extraction is feature construction: rows are copied and mapped, and only
row counts and sizes are reported. Labels and statuses are not read from the cohort
table, and nothing compares the archive record with the latest record here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd

from trial_termination_risk.archives import mapping
from trial_termination_risk.archives.catalog import MATCH_TABLE
from trial_termination_risk.paths import archive_dir, derived_dir

# Columns kept per table, by canonical name (after mapping.COLUMN_RENAMES). Month-year
# columns are read to detect month-only dates and then dropped; the mapping adds a
# `<date>_month_only` flag instead. Free-text fields other than the eligibility criteria
# (titles, descriptions, why_stopped) are not kept: no planned feature uses them, and
# why_stopped is never a feature.
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {
    "studies": (
        "nct_id", "study_first_submitted_date", "study_type", "phase", "overall_status",
        "start_date", "start_date_type", "primary_completion_date", "primary_completion_date_type",
        "completion_date", "completion_date_type", "enrollment", "enrollment_type", "number_of_arms",
        "has_dmc", "is_fda_regulated_drug", "is_fda_regulated_device",
    ),
    "sponsors": ("nct_id", "agency_class", "lead_or_collaborator", "name"),
    "designs": (
        "nct_id", "allocation", "intervention_model", "primary_purpose", "masking", *mapping.MASKED_ROLE_FLAGS,
    ),
    "design_groups": ("nct_id", "group_type"),
    "interventions": ("nct_id", "intervention_type"),
    "browse_conditions": ("nct_id", "mesh_term"),
    "countries": ("nct_id", "name", "removed"),
    "facilities": ("nct_id", "status", "city", "state", "country"),
    "eligibilities": ("nct_id", "gender", "minimum_age", "maximum_age", "healthy_volunteers", "criteria"),
    "calculated_values": (
        "nct_id", "number_of_facilities", "has_us_facility", "has_single_facility",
        "minimum_age_num", "maximum_age_num", "minimum_age_unit", "maximum_age_unit",
    ),
}
# Typed columns; every other kept column is a string (AACT flat files are all text).
DATE_COLUMNS = {"study_first_submitted_date", "start_date", "primary_completion_date", "completion_date"}
INTEGER_COLUMNS = {
    "enrollment", "number_of_arms", "number_of_facilities", "minimum_age_num", "maximum_age_num",
}
# Read alongside the kept columns, used by the mapping, then dropped.
HELPER_COLUMNS: dict[str, tuple[str, ...]] = {"studies": tuple(mapping.DATE_PRECISION_COLUMNS.values())}


def select_columns(table: str, available: list[str]) -> tuple[list[str], list[str]]:
    """Raw columns to read from an archive table, and kept columns it lacks.

    A kept column may be present under an old name (mapping.COLUMN_RENAMES); the old
    name is read and renamed later. Missing columns are returned, not raised, so the
    caller can report them; they are written as NULL so every archive has one layout.
    """
    reverse = {new: old for old, new in mapping.COLUMN_RENAMES.get(table, {}).items()}
    read, missing = [], []
    for col in TABLE_COLUMNS[table] + HELPER_COLUMNS.get(table, ()):
        if col in available:
            read.append(col)
        elif col in reverse and reverse[col] in available:
            read.append(reverse[col])
        elif col in TABLE_COLUMNS[table]:
            missing.append(col)
    return read, missing


def map_rows(table: str, raw: pd.DataFrame, missing: list[str], archive_date: str) -> pd.DataFrame:
    """Mapped rows for one table, in the fixed column layout, with provenance columns."""
    mapped, _ = mapping.map_table(table, raw, strict=True)
    for col in missing:
        mapped[col] = pd.Series(pd.NA, index=mapped.index, dtype="string")
    keep = list(TABLE_COLUMNS[table]) + [c for c in mapped if c.endswith("_month_only")]
    out = mapped[keep].copy()
    for col in out:
        if col in DATE_COLUMNS:
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif col in INTEGER_COLUMNS:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        elif not col.endswith("_month_only"):
            out[col] = out[col].astype("string")
    out["archive_date"] = pd.Timestamp(archive_date)
    out["mapping_version"] = mapping.MAPPING_VERSION
    return out


def extract_table(
    con: duckdb.DuckDBPyConnection, folder: Path, table: str, archive_date: str
) -> tuple[pd.DataFrame, list[str]]:
    """Rows of `table` for the trials in the connection's `wanted` table, mapped."""
    path = (folder / f"{table}.txt").as_posix()
    source = (f"read_csv('{path}', delim='|', header=true, quote='\"', escape='\"', "
              "all_varchar=true, strict_mode=false)")
    available = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()]
    read, missing = select_columns(table, available)
    cols = ", ".join(f't."{c}"' for c in read)
    raw = con.execute(f"SELECT {cols} FROM {source} t JOIN wanted w ON t.nct_id = w.nct_id").df()
    return map_rows(table, raw, missing, archive_date), missing


def extract_archive(archive_date: str, nct_ids: list[str], folder: Path, dest: Path) -> dict:
    """Extract every needed table for `nct_ids` from the archive text files in `folder`."""
    dest.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(nct_ids))}))
    stats: dict = {"archive_date": archive_date, "mapping_version": mapping.MAPPING_VERSION,
                   "trials_matched": len(set(nct_ids)), "tables": {}}
    for table in TABLE_COLUMNS:
        rows, missing = extract_table(con, folder, table, archive_date)
        out = dest / f"{table}.parquet"
        rows.to_parquet(out, index=False)
        stats["tables"][table] = {
            "rows": len(rows),
            "trials": int(rows["nct_id"].nunique()),
            "bytes": out.stat().st_size,
            "missing_columns": missing,
        }
    found = stats["tables"]["studies"]["trials"]
    stats["trials_in_archive"] = found
    stats["trials_missing_from_archive"] = stats["trials_matched"] - found
    stats["extracted_bytes"] = sum(t["bytes"] for t in stats["tables"].values())
    stats["unpacked_bytes"] = sum(p.stat().st_size for p in folder.glob("*.txt"))
    stats["unpacked_bytes_needed_tables"] = sum((folder / f"{t}.txt").stat().st_size for t in TABLE_COLUMNS)
    zips = list(folder.glob("*.zip"))
    stats["zip_bytes"] = zips[0].stat().st_size if zips else None
    (dest / "extract_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8", newline="\n")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract matched cohort trials from one AACT monthly archive.")
    parser.add_argument("--archive", required=True, help="archive date, YYYY-MM-DD")
    args = parser.parse_args()
    match = pd.read_parquet(derived_dir() / f"{MATCH_TABLE}.parquet")
    ids = match.loc[match["archive_date"] == pd.Timestamp(args.archive), "nct_id"].tolist()
    if not ids:
        raise SystemExit(f"no matched trials have {args.archive} as their first archive")
    folder = archive_dir(args.archive)
    if not (folder / "studies.txt").exists():
        raise SystemExit(f"archive text files not found in {folder}; extract the zip there first")
    stats = extract_archive(args.archive, ids, folder, folder / "extracted")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

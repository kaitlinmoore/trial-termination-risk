"""Extract matched cohort trials' rows from AACT monthly archives into parquet.

Usage:
    uv run python -m trial_termination_risk.archives.extract --all [--force]
    uv run python -m trial_termination_risk.archives.extract --archive YYYY-MM-DD [--archive ...] [--force]

For the cohort trials whose matched archive (the match table named in
`configs/archive_view_v3.yaml`, matching v3) is a given archive,
reads their rows from the tables the archive view needs, keeps the columns listed in
TABLE_COLUMNS, maps them to the pinned snapshot's canonical names and values
(`archives/mapping.py`, strict: an unmapped value stops that archive), and writes one
parquet file per table to `DATA_DIR/archives/<YYYYMMDD>/extracted/`. Every output row
carries `archive_date` and `mapping_version`.

Running the needed archives:
- Incremental and idempotent. An archive whose `extracted/extract_stats.json` records
  a completed run with the current mapping version and the same set of trials is
  skipped, so an interrupted run picks up where it stopped. `--force` re-extracts.
- Only the eleven needed tables are unpacked, into a temporary folder inside the archive
  folder (`unpack.py`); that folder and the files written to it are removed afterwards.
  The zip is only read.
- Output goes to a staging folder and replaces `extracted/` only when every table is
  done, so a crash never leaves a half-written extraction that looks complete.
- Strict mapping. An unmapped value, a date in no known form or a non-numeric count
  stops that archive: `extract_stopped.json` in the archive folder records the table,
  column and values, any earlier extraction is left as it was, and the run continues
  with the next archive.
- `docs/archive_extraction.md` summarizes every needed archive's stats.

This is the archive view the feature builder reads (assembled by `view.py`). It holds
as-archived values only; features computed from it carry the source tag `archive`.

Held-out rule. Extraction is feature construction: rows are copied and mapped, and only
row counts and sizes are reported. Labels and statuses are not read from the cohort
table, and nothing compares the archive record with the latest record here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd

from trial_termination_risk.archives import mapping
from trial_termination_risk.archives.catalog import (
    current_match_table,
    load_catalog,
    md,
)
from trial_termination_risk.archives.unpack import find_zip, unpacked_tables
from trial_termination_risk.paths import DOCS_DIR, archive_dir, derived_dir

STATS_FILE = "extract_stats.json"
STOPPED_FILE = "extract_stopped.json"
STAGING_PREFIX = "_extracting_"

# Columns kept per table, by canonical name (after mapping.COLUMN_RENAMES). Month-year
# columns are read to detect month-only dates and then dropped; the mapping adds a
# `<date>_month_only` flag instead. Free-text fields other than the eligibility criteria
# (titles, descriptions, why_stopped) are not kept: no planned feature uses them, and
# why_stopped is never a feature. `design_outcomes` keeps only each row's outcome type
# (primary, secondary, other), for the outcome counts: measures, time frames and
# descriptions are never read.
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
    "design_outcomes": ("nct_id", "outcome_type"),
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
    name is read and renamed later. Archives from 2018-02-01 to 2018-05-01 carry both
    names; the current one is read. Missing columns are returned, not raised, so the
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


def non_numeric_counts(table: str, mapped: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """Values of integer columns that are present but not numbers (they would become NULL)."""
    found = {}
    for col in sorted(INTEGER_COLUMNS & set(mapped.columns)):
        raw = mapped[col]
        bad = raw.notna() & (raw.astype("string").str.strip() != "") & pd.to_numeric(raw, errors="coerce").isna()
        if bad.any():
            found[(table, col)] = sorted(raw[bad].astype(str).unique())
    return found


def map_rows(table: str, raw: pd.DataFrame, missing: list[str], archive_date: str) -> pd.DataFrame:
    """Mapped rows for one table, in the fixed column layout, with provenance columns."""
    mapped, _ = mapping.map_table(table, raw, strict=True)
    bad_counts = non_numeric_counts(table, mapped)
    if bad_counts:
        raise mapping.UnmappedValues(bad_counts)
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


def trial_set_digest(nct_ids: Sequence[str]) -> str:
    """SHA-256 of the sorted, distinct trial ids: tells whether an archive's match changed."""
    return hashlib.sha256("\n".join(sorted(set(nct_ids))).encode()).hexdigest()


def extract_archive(archive_date: str, nct_ids: list[str], folder: Path, dest: Path) -> dict:
    """Extract every needed table for `nct_ids` from the archive text files in `folder`."""
    dest.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(nct_ids))}))
    stats: dict = {"archive_date": archive_date, "status": "ok", "mapping_version": mapping.MAPPING_VERSION,
                   "trials_matched": len(set(nct_ids)), "trial_set_sha256": trial_set_digest(nct_ids),
                   "tables": {}}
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
    (dest / STATS_FILE).write_text(json.dumps(stats, indent=2), encoding="utf-8", newline="\n")
    return stats


def output_files() -> list[str]:
    """Files an extraction writes to `extracted/`: one parquet per table, then the stats."""
    return [f"{t}.parquet" for t in TABLE_COLUMNS] + [STATS_FILE]


def read_stats(folder: Path) -> dict | None:
    """The stats of the extraction in `folder/extracted`, or None if there is none."""
    path = folder / "extracted" / STATS_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def is_current(folder: Path, nct_ids: Sequence[str]) -> bool:
    """True when `extracted/` holds a completed run with this mapping version and trial set."""
    stats = read_stats(folder)
    return bool(
        stats
        and stats.get("status") == "ok"
        and stats.get("mapping_version") == mapping.MAPPING_VERSION
        and stats.get("trial_set_sha256") == trial_set_digest(nct_ids)
        and all((folder / "extracted" / f).exists() for f in output_files())
    )


def _replace_outputs(staging: Path, dest: Path) -> None:
    """Move a completed extraction from `staging` into `dest`, replacing only the known outputs."""
    dest.mkdir(exist_ok=True)
    for name in output_files():
        (dest / name).unlink(missing_ok=True)
    for name in output_files():
        if name != STATS_FILE:
            (staging / name).replace(dest / name)
    # The stats file goes last: its presence marks the extraction complete.
    (staging / STATS_FILE).replace(dest / STATS_FILE)


def run_archive(archive_date: str, nct_ids: Sequence[str], force: bool = False) -> dict:
    """Extract one archive from its zip, unless already current. Returns a result record.

    `status` is `skipped` (already current), `extracted`, `stopped` (strict mapping) or
    `no_zip`. A stop is recorded in `extract_stopped.json`; a success removes that file.
    """
    folder = archive_dir(archive_date)
    result = {"archive_date": archive_date, "trials": len(set(nct_ids))}
    if not force and is_current(folder, nct_ids):
        return {**result, "status": "skipped"}
    try:
        zip_path = find_zip(folder)
    except FileNotFoundError as exc:
        return {**result, "status": "no_zip", "detail": str(exc)}
    started = time.monotonic()
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=folder))
    try:
        with unpacked_tables(zip_path, list(TABLE_COLUMNS), folder) as tmp:
            absent = [t for t in TABLE_COLUMNS if not (tmp / f"{t}.txt").exists()]
            if absent:
                raise FileNotFoundError(f"tables missing from {zip_path.name}: {absent}")
            stats = extract_archive(archive_date, list(nct_ids), tmp, staging)
        stats["zip_file"] = zip_path.name
        stats["zip_bytes"] = zip_path.stat().st_size
        stats["elapsed_seconds"] = round(time.monotonic() - started, 1)
        (staging / STATS_FILE).write_text(json.dumps(stats, indent=2), encoding="utf-8", newline="\n")
        _replace_outputs(staging, folder / "extracted")
        (folder / STOPPED_FILE).unlink(missing_ok=True)
        return {**result, "status": "extracted", "elapsed_seconds": stats["elapsed_seconds"]}
    except mapping.UnmappedValues as exc:
        stop = {
            "archive_date": archive_date,
            "mapping_version": mapping.MAPPING_VERSION,
            "unmapped": [{"table": t, "column": c, "values": v} for (t, c), v in exc.found.items()],
        }
        (folder / STOPPED_FILE).write_text(json.dumps(stop, indent=2), encoding="utf-8", newline="\n")
        return {**result, "status": "stopped", "detail": str(exc)}
    finally:
        for name in output_files():
            (staging / name).unlink(missing_ok=True)
        staging.rmdir()


def needed_archives() -> list[str]:
    """Dates of the catalog's needed archives, oldest first."""
    return [a.date for a in load_catalog() if a.needed]


def trials_by_archive(match: pd.DataFrame) -> dict[str, list[str]]:
    """Matched trial ids per archive date (ISO)."""
    m = match.dropna(subset=["archive_date"])
    return {d.strftime("%Y-%m-%d"): sorted(g["nct_id"]) for d, g in m.groupby("archive_date")}


def summary(dates: Sequence[str]) -> str:
    """docs/archive_extraction.md: one row per needed archive, from its stats or stop record."""
    rows = []
    for d in dates:
        folder = archive_dir(d)
        stats = read_stats(folder)
        row: dict = {"archive": d, "status": "not extracted"}
        if stats:
            t = stats["tables"]
            current = stats.get("mapping_version") == mapping.MAPPING_VERSION
            row.update({
                "status": stats.get("status", "ok") if current else f"old mapping ({stats.get('mapping_version')})",
                "trials_matched": stats["trials_matched"],
                "trials_found": stats["trials_in_archive"],
                "studies_rows": t["studies"]["rows"],
                "facilities_rows": t["facilities"]["rows"],
                "extracted_KiB": round(stats["extracted_bytes"] / 1024),
                "unpacked_MiB": round(stats["unpacked_bytes_needed_tables"] / 2**20),
                "zip_MiB": round(stats["zip_bytes"] / 2**20) if stats.get("zip_bytes") else None,
                "seconds": stats.get("elapsed_seconds"),
                "missing_columns": "; ".join(f"{k}: {', '.join(v['missing_columns'])}"
                                             for k, v in t.items() if v["missing_columns"]) or "-",
            })
        stopped = folder / STOPPED_FILE
        if stopped.exists():
            info = json.loads(stopped.read_text(encoding="utf-8"))
            row["status"] = "stopped: " + "; ".join(
                f"{u['table']}.{u['column']} {u['values'][:5]}" for u in info["unmapped"])
        rows.append(row)
    frame = pd.DataFrame(rows).set_index("archive")
    ok = frame[frame["status"] == "ok"]
    matched = int(pd.to_numeric(frame.get("trials_matched"), errors="coerce").fillna(0).sum()) if len(frame) else 0
    head = [
        "# Archive extraction (generated)\n",
        ("Generated by `trial_termination_risk.archives.extract`; do not edit by hand. One row per needed "
         f"archive. Mapping: {mapping.MAPPING_VERSION}. Counts and sizes only; no role or label is read.\n"),
        (f"Extracted with the current mapping: {len(ok)} of {len(frame)} archives. Trials found: "
         f"{int(ok['trials_found'].sum()) if len(ok) else 0} of {matched} matched. "
         f"Extracted parquet: {(ok['extracted_KiB'].sum() if len(ok) else 0) / 1024:.1f} MiB. "
         f"Run time (sum of per-archive times): {(ok['seconds'].sum() if len(ok) else 0) / 60:.1f} minutes.\n"),
    ]
    return "\n".join(head) + "\n" + md(frame, ".1f") + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract matched cohort trials from AACT monthly archives.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--all", action="store_true", help="every needed archive in the catalog")
    which.add_argument("--archive", action="append", help="archive date, YYYY-MM-DD (repeatable)")
    parser.add_argument("--force", action="store_true", help="re-extract even when the extraction is current")
    args = parser.parse_args()
    # The match named in the view config (archive_match_v3): which trials each archive serves.
    match = pd.read_parquet(derived_dir() / f"{current_match_table()}.parquet")
    by_archive = trials_by_archive(match)
    dates = needed_archives() if args.all else args.archive
    started = time.monotonic()
    for d in dates:
        ids = by_archive.get(d, [])
        if not ids:
            print(f"{d}: no matched trial has this as its first archive; skipped", flush=True)
            continue
        try:
            result = run_archive(d, ids, force=args.force)
        except Exception as exc:  # noqa: BLE001 - one bad archive must not end a long run
            result = {"archive_date": d, "status": "error", "detail": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(result), flush=True)
    print(f"elapsed {(time.monotonic() - started) / 60:.1f} minutes", flush=True)
    dest = DOCS_DIR / "archive_extraction.md"
    dest.write_text(summary(needed_archives()), encoding="utf-8", newline="\n")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()

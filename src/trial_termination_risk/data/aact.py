"""Read the pinned AACT flat-file snapshot with DuckDB.

AACT publishes its database as one pipe-delimited text file per table. DuckDB queries
those files in place, so no PostgreSQL install is needed and nothing is copied into the
repo. Every column is read as text (`all_varchar`) and cast explicitly where needed:
type sniffing on multi-gigabyte files with free text is fragile, and explicit casts make
the date handling visible.

The data audit and the cohort-table build (`cohort_table.py`) both read through here.
The cohort table, not this reader, is the contract later steps rely on (`schema.py`).
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from trial_termination_risk.paths import aact_dir

# Tables the audit and cohort need, and the columns each must have. Checked on connect
# so a renamed column fails with a clear message instead of a silent NULL.
REQUIRED_COLUMNS: dict[str, set[str]] = {
    "studies": {
        "nct_id",
        "study_type",
        "phase",
        "overall_status",
        "why_stopped",
        "study_first_submitted_date",
        "study_first_posted_date",
        "last_update_submitted_date",
        "start_date",
        "primary_completion_date",
        "completion_date",
        "enrollment",
        "enrollment_type",
    },
    "sponsors": {"nct_id", "agency_class", "lead_or_collaborator", "name"},
    "eligibilities": {"nct_id", "criteria"},
}


def snapshot_path(snapshot_date: str) -> Path:
    """Folder holding the unpacked flat files for a snapshot date (YYYY-MM-DD)."""
    return aact_dir(snapshot_date)


def connect(
    snapshot_dir: Path, tables: list[str] | None = None, check_columns: bool = True
) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB connection with one view per AACT table file.

    `tables` defaults to every `*.txt` file in the folder. Views read the files lazily.
    `check_columns` checks REQUIRED_COLUMNS, which describe the pinned snapshot's layout.
    Older monthly archives use other column names (`first_received_date` for
    `study_first_submitted_date`, for example), so the archive reader turns the check
    off and applies its own column mapping (`archives/mapping.py`) instead.
    """
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(f"AACT snapshot folder not found: {snapshot_dir}")
    con = duckdb.connect()
    names = tables or sorted(p.stem for p in snapshot_dir.glob("*.txt"))
    for name in names:
        path = (snapshot_dir / f"{name}.txt").as_posix()
        con.execute(
            f"""CREATE VIEW {name} AS SELECT * FROM read_csv(
                '{path}', delim='|', header=true, quote='"', escape='"',
                all_varchar=true, strict_mode=false)"""
        )
    if check_columns:
        _check_columns(con, [n for n in names if n in REQUIRED_COLUMNS])
    return con


def _check_columns(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
    for table in tables:
        present = {row[0] for row in con.execute(f"DESCRIBE {table}").fetchall()}
        missing = REQUIRED_COLUMNS[table] - present
        if missing:
            raise KeyError(f"AACT table {table} lacks columns {sorted(missing)}")


# One lead sponsor per trial. If a record lists more than one lead (should not happen),
# the lowest sponsor row id is kept and the audit reports how many trials that affected.
LEAD_SPONSOR_SQL = """
    SELECT nct_id, agency_class, name
    FROM (
        SELECT nct_id, agency_class, name,
               row_number() OVER (PARTITION BY nct_id ORDER BY TRY_CAST(id AS BIGINT)) AS rn
        FROM sponsors
        WHERE lower(lead_or_collaborator) = 'lead'
    ) WHERE rn = 1
"""


def cohort_candidates(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """One row per trial with the fields the cohort rule and the audit need.

    Dates come back as DATE (NULL when missing or unparseable). Free-text fields are
    not returned; only whether `why_stopped` is non-empty.
    """
    return con.execute(
        f"""
        SELECT s.nct_id,
               s.study_type,
               s.phase,
               s.overall_status,
               (s.why_stopped IS NOT NULL AND trim(s.why_stopped) <> '') AS has_why_stopped,
               TRY_CAST(s.study_first_submitted_date AS DATE) AS study_first_submitted_date,
               TRY_CAST(s.study_first_posted_date AS DATE) AS study_first_posted_date,
               TRY_CAST(s.last_update_submitted_date AS DATE) AS last_update_submitted_date,
               TRY_CAST(s.start_date AS DATE) AS start_date,
               TRY_CAST(s.primary_completion_date AS DATE) AS primary_completion_date,
               TRY_CAST(s.completion_date AS DATE) AS completion_date,
               lead.agency_class AS lead_sponsor_class,
               lead.name AS lead_sponsor_name
        FROM studies s
        LEFT JOIN ({LEAD_SPONSOR_SQL}) lead USING (nct_id)
        """
    ).df()

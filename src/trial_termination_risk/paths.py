"""Single place that resolves where project data lives.

Data never sits in the repo. `DATA_DIR` (from the environment or the repo's `.env`)
points at a folder outside the checkout, so every worktree shares one copy of the
AACT snapshot and fetched record history. When `DATA_DIR` is unset, the gitignored
`./data` folder at the repo root is the fallback, so a fresh clone still runs.

Every module that reads or writes data calls these helpers instead of building
paths itself; that is what keeps data paths out of the code.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from dotenv import load_dotenv

# src/trial_termination_risk/paths.py -> repo root is two levels above the package.
REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DOCS_DIR = REPO_ROOT / "docs"


def data_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the project data folder.

    `env` exists so tests can pass a plain dict. When it is None, the repo's `.env`
    is loaded first (without overriding variables already set in the shell) and the
    process environment is used.
    """
    if env is None:
        load_dotenv(REPO_ROOT / ".env", override=False)
        env = os.environ
    value = env.get("DATA_DIR", "").strip()
    if value:
        return Path(value).expanduser()
    return REPO_ROOT / "data"


def aact_dir(snapshot_date: str, env: Mapping[str, str] | None = None) -> Path:
    """Folder holding the unpacked AACT flat files for one pinned snapshot.

    `snapshot_date` is ISO (YYYY-MM-DD). The folder uses AACT's own compact form
    (YYYYMMDD), so it matches the archive name `<YYYYMMDD>_export_ctgov.zip` that
    sits beside the extracted tables.
    """
    return data_dir(env) / "aact" / snapshot_date.replace("-", "")


def history_dir(env: Mapping[str, str] | None = None) -> Path:
    """Folder for fetched ClinicalTrials.gov record-history responses."""
    return data_dir(env) / "history"


def derived_dir(env: Mapping[str, str] | None = None) -> Path:
    """Folder for intermediate tables built from the snapshot (never committed)."""
    return data_dir(env) / "derived"


def archives_dir(env: Mapping[str, str] | None = None) -> Path:
    """Folder holding downloaded AACT monthly archives, one subfolder per archive date."""
    return data_dir(env) / "archives"


def archive_dir(archive_date: str, env: Mapping[str, str] | None = None) -> Path:
    """Folder for one monthly archive (`archive_date` ISO, folder YYYYMMDD).

    Holds the zip as downloaded, its extracted text files while they are needed, and
    `extracted/` with the parquet rows kept for cohort trials.
    """
    return archives_dir(env) / archive_date.replace("-", "")

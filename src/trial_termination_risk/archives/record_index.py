"""Which records each AACT monthly archive holds: its set of `nct_id`s, cached per archive.

Matching v3 sends a trial to the first archive after its first posting that actually
holds its record, so it needs, for each archive, the ids in that archive's `studies`
table. Reading them means unpacking `studies.txt` (a few hundred MB) from the zip, so
the set is computed once and cached beside the zip:

    DATA_DIR/archives/<YYYYMMDD>/record_index/nct_ids.parquet   one column, nct_id
    DATA_DIR/archives/<YYYYMMDD>/record_index/source.json       zip name and byte size

The cache is reused while the zip's name and size are unchanged. Only the `nct_id`
column is read; no other field of any record is touched, so the index is metadata
(record presence), like the posting dates matching already uses.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import duckdb
import pandas as pd

from trial_termination_risk.archives.unpack import find_zip, unpacked_tables
from trial_termination_risk.paths import archive_dir

INDEX_FOLDER = "record_index"
INDEX_FILE = "nct_ids.parquet"
SOURCE_FILE = "source.json"


def read_nct_ids(studies_txt: Path) -> set[str]:
    """Distinct `nct_id` values of one unpacked `studies.txt`; no other column is projected."""
    source = (f"read_csv('{studies_txt.as_posix()}', delim='|', header=true, quote='\"', escape='\"', "
              "all_varchar=true, strict_mode=false)")
    rows = duckdb.connect().execute(f"SELECT DISTINCT nct_id FROM {source} WHERE nct_id IS NOT NULL").fetchall()
    return {r[0] for r in rows}


def _source_record(zip_path: Path) -> dict:
    return {"zip_file": zip_path.name, "zip_bytes": zip_path.stat().st_size}


def archive_nct_ids(archive_date: str, folder: Path | None = None) -> set[str]:
    """The ids in one archive's `studies` table, from the cache or (once) from its zip.

    `folder` defaults to the archive's folder under DATA_DIR. Raises FileNotFoundError
    when the archive has no zip and no usable cache.
    """
    folder = folder if folder is not None else archive_dir(archive_date)
    cache = folder / INDEX_FOLDER
    zip_path = find_zip(folder)
    want = _source_record(zip_path)
    source = cache / SOURCE_FILE
    if (source.exists() and (cache / INDEX_FILE).exists()
            and json.loads(source.read_text(encoding="utf-8")) == want):
        return set(pd.read_parquet(cache / INDEX_FILE)["nct_id"])
    with unpacked_tables(zip_path, ["studies"], folder) as tmp:
        if not (tmp / "studies.txt").exists():
            raise FileNotFoundError(f"no studies.txt in {zip_path.name}")
        ids = read_nct_ids(tmp / "studies.txt")
    cache.mkdir(exist_ok=True)
    pd.DataFrame({"nct_id": sorted(ids)}).to_parquet(cache / INDEX_FILE, index=False)
    # Written last: its presence and content mark the cached index as complete and current.
    source.write_text(json.dumps(want, indent=2), encoding="utf-8", newline="\n")
    return ids


def cached_lookup(loader: Callable[[str], set[str]] = archive_nct_ids) -> Callable[[str], set[str]]:
    """A lookup that loads each archive's id set at most once in this process."""
    memo: dict[str, set[str]] = {}

    def holds(archive_date: str) -> set[str]:
        if archive_date not in memo:
            memo[archive_date] = loader(archive_date)
        return memo[archive_date]

    return holds

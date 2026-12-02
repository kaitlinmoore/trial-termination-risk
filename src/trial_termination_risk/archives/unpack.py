"""Unpack only the needed tables of one archive zip into a temporary folder, then remove them.

An AACT monthly archive unpacks to 4-7 GB of text, but the archive view needs ten
tables (about 1-1.5 GB). `unpacked_tables` writes just those members to a new folder
made for this run, yields it, and afterwards deletes exactly the files it wrote and the
folder, nothing else. The zip is opened read-only and never changed.

Safety. Archives are downloaded files, so member names are not trusted: only members
named exactly `<table>.txt` at the top level of the zip are read, and each is written
under a name built here, never under the name stored in the zip.
"""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

TMP_PREFIX = "_unpacked_"


def find_zip(folder: Path) -> Path:
    """The single zip in an archive folder (error if none or several)."""
    zips = sorted(folder.glob("*.zip"))
    if len(zips) != 1:
        raise FileNotFoundError(f"expected one zip in {folder}, found {len(zips)}")
    return zips[0]


def table_members(zf: zipfile.ZipFile, tables: Sequence[str]) -> dict[str, zipfile.ZipInfo]:
    """The zip member for each wanted table: a top-level file named `<table>.txt`."""
    by_name = {i.filename: i for i in zf.infolist() if not i.is_dir()}
    return {t: by_name[f"{t}.txt"] for t in tables if f"{t}.txt" in by_name}


@contextmanager
def unpacked_tables(zip_path: Path, tables: Sequence[str], parent: Path) -> Iterator[Path]:
    """Yield a fresh folder under `parent` holding `<table>.txt` for each table in the zip.

    Tables missing from the zip are simply absent from the folder; the caller decides
    whether that is an error. On exit (normal or not) the files written here and the
    folder are removed.
    """
    folder = Path(tempfile.mkdtemp(prefix=TMP_PREFIX, dir=parent))
    written: list[Path] = []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for table, info in table_members(zf, tables).items():
                target = folder / f"{table}.txt"
                with zf.open(info) as src, target.open("wb") as dst:
                    written.append(target)
                    shutil.copyfileobj(src, dst, length=1 << 20)
        yield folder
    finally:
        for f in written:
            f.unlink(missing_ok=True)
        folder.rmdir()

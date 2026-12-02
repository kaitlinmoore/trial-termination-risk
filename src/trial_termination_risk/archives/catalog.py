"""AACT monthly-archive catalog, and the match of each 2017-2019 cohort trial to an archive.

Usage:
    uv run python -m trial_termination_risk.archives.catalog [--from-list CSV] [--snapshot YYYY-MM-DD]

The archive view of a trial is its record in the first AACT monthly archive dated
strictly after the trial's first posting: the earliest copy of the record that AACT
kept. This module:

1. keeps the catalog of archives (`configs/archives.yaml`): date, AACT id, listed size,
   URL, whether the archive is needed, and for downloaded archives the real file count,
   byte size and SHA-256. `--from-list` seeds it from AACT's archive list (a CSV with
   archive_date, aact_snapshot_id, listed_size, text_files, download_url); later runs
   read the catalog itself and refresh what is on disk.
2. matches every cohort trial with role `heldout` or `drift_dev` to its first archive
   and writes `DATA_DIR/derived/archive_match_v1.parquet` (nct_id, role, archive_date,
   lag_days), its own table keyed on nct_id. The cohort table is not changed.
3. writes matching v2, `DATA_DIR/derived/archive_match_v2.parquet`: v1's columns plus
   `posting_lag_days` (registration to first posting) and the `delayed_posting` flag,
   whose threshold is set in `configs/archive_view_v2.yaml`. v1 is kept unchanged.
4. writes matching v3, `DATA_DIR/derived/archive_match_v3.parquet`: each trial goes to
   the first archive dated strictly after its first posting **that holds its record**
   (by nct_id in that archive's `studies` table, `record_index.py`). v2's columns, with
   archive_date and lag_days now from that archive, plus `strict_archive_date` (v2's
   archive), `archives_skipped` and `match_status`. v2 is kept unchanged. The catalog's
   `needed` flags and the extraction follow v3.
5. writes the aggregate match statistics to `docs/archive_matching.md`.

Why strictly after. AACT builds an archive from data ClinicalTrials.gov processed the
day before (the 2017-02-18 archive says "processed this data on February 17, 2017"),
so a record first posted on an archive's own date is not in it. In the 2017-02-18
archive, every trial posted through 2017-02-17 is present and none posted later is.

Why membership (v3). In 2017, new records reached AACT weeks after first posting: 259
held-out trials posted before an archive's processing cutoff were absent from it and
present in a later one. Strictly-after stays the lower bound; v3 moves on from there to
the first archive that has the record, so every trial gets the earliest copy AACT kept.

Held-out rule. Matching uses posting dates, archive dates and record presence only
(metadata). No label, status or field value is read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from trial_termination_risk.archives.record_index import cached_lookup
from trial_termination_risk.data.cohort_table import load_cohort_table
from trial_termination_risk.data.split import load_split
from trial_termination_risk.paths import CONFIG_DIR, DOCS_DIR, archive_dir, derived_dir

CATALOG_PATH = CONFIG_DIR / "archives.yaml"
VIEW_CONFIG_PATH = CONFIG_DIR / "archive_view_v2.yaml"
MATCH_TABLE = "archive_match_v1"
MATCH_TABLE_V2 = "archive_match_v2"
MATCH_TABLE_V3 = "archive_match_v3"
MATCH_ROLES = ("heldout", "drift_dev")
MATCH_COLUMNS = ("nct_id", "role", "archive_date", "lag_days")
MATCH_V2_COLUMNS = (*MATCH_COLUMNS, "posting_lag_days", "delayed_posting")
MATCH_V3_COLUMNS = (*MATCH_V2_COLUMNS, "strict_archive_date", "archives_skipped", "match_status")
# match_status in v3: matched; no archive dated after first posting; or archives in
# range exist but none of them holds the record.
MATCH_STATUSES = ("matched", "no_archive_in_range", "not_in_any_archive")
# Candidate delayed-posting thresholds shown in docs/archive_matching.md (days).
POSTING_LAG_CANDIDATES = (14, 30, 45, 60, 90, 120, 180, 365)
# The COVID window starts here (methodology). Trials whose first archive falls on or
# after it are counted, because their archive record may already reflect the pandemic.
COVID_START = pd.Timestamp("2020-03-01")


@dataclass(frozen=True)
class Archive:
    """One AACT monthly archive.

    `listed_size` and `listed_text_files` are what AACT's list says; the listed file
    count has proved unreliable (52 listed, 40 in the 2017-02-18 zip), so the real
    count is recorded as `tables` once the zip is on disk. `needed` is set by the match:
    true when the archive is the first archive of at least one matched trial.
    """

    date: str
    aact_id: int
    listed_size: str
    listed_text_files: int
    url: str
    needed: bool | None = None
    serves: int | None = None
    downloaded: bool = False
    zip_file: str | None = None
    bytes: int | None = None
    sha256: str | None = None
    tables: int | None = None


def listed_size_bytes(text: str) -> int:
    """AACT's listed size ('622 MB', '1.1 GB') in bytes, reading MB as MiB.

    The 2017-02-18 zip is 652,242,624 bytes, which is 622.0 MiB, matching its listed
    '622 MB'. Sizes listed in GB carry one decimal, so they are rough.
    """
    m = re.fullmatch(r"\s*([\d.]+)\s*(MB|GB)\s*", text)
    if not m:
        raise ValueError(f"unrecognized listed size {text!r}")
    return int(float(m.group(1)) * 1024 ** (2 if m.group(2) == "MB" else 3))


def read_archive_list(path: Path) -> list[Archive]:
    """Archives from AACT's list, exported as CSV, sorted by date."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    archives = [
        Archive(
            date=date.fromisoformat(r["archive_date"]).isoformat(),
            aact_id=int(r["aact_snapshot_id"]),
            listed_size=r["listed_size"].strip(),
            listed_text_files=int(r["text_files"]),
            url=r["download_url"].strip(),
        )
        for r in rows
    ]
    return sorted(archives, key=lambda a: a.date)


def load_catalog(path: Path = CATALOG_PATH) -> list[Archive]:
    """The catalog in `configs/archives.yaml`, sorted by date."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return sorted((Archive(**{**a, "date": str(a["date"])}) for a in raw["archives"]), key=lambda a: a.date)


_HEADER = """\
# AACT monthly archives, 2017-2020: the catalog for the archive view.
# Generated by `uv run python -m trial_termination_risk.archives.catalog`; rerun it after
# downloading an archive to DATA_DIR/archives/<YYYYMMDD>/ rather than editing by hand.
#
# listed_size, listed_text_files: as AACT's archive list gives them (file counts there
#   are unreliable; `tables` is the real count of text files in the zip).
# needed: the archive is the matched archive (matching v3: the first archive dated
#   strictly after first posting that holds the record) of at least one heldout or
#   drift_dev trial (`serves` of them). Matching rule and lag statistics:
#   docs/archive_matching.md.
# downloaded, zip_file, bytes, sha256, tables: filled in from the zip on disk.
"""


def write_catalog(archives: Sequence[Archive], path: Path = CATALOG_PATH) -> None:
    body = yaml.safe_dump(
        {"version": "archives_v1", "archives": [asdict(a) for a in archives]},
        sort_keys=False,
        default_flow_style=False,
        width=120,
    )
    path.write_text(_HEADER + body, encoding="utf-8", newline="\n")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def refresh_downloads(archives: Sequence[Archive]) -> list[Archive]:
    """Record the zip on disk for each archive: name, bytes, SHA-256 and real table count.

    The checksum is recomputed only when the catalog has none or the size changed, so
    rerunning after one new download doesn't rehash every archive.
    """
    out = []
    for a in archives:
        folder = archive_dir(a.date)
        zips = sorted(folder.glob("*.zip")) if folder.is_dir() else []
        if not zips:
            out.append(replace(a, downloaded=False))
            continue
        if len(zips) > 1:
            raise ValueError(f"more than one zip in {folder}: {[z.name for z in zips]}")
        z = zips[0]
        size = z.stat().st_size
        digest = a.sha256 if (a.sha256 and a.bytes == size and a.zip_file == z.name) else sha256_file(z)
        with zipfile.ZipFile(z) as zf:
            tables = sum(1 for n in zf.namelist() if n.lower().endswith(".txt"))
        out.append(replace(a, downloaded=True, zip_file=z.name, bytes=size, sha256=digest, tables=tables))
    return out


def first_archive_after(posted: pd.Series, archive_dates: Sequence[str | date]) -> pd.Series:
    """For each posting date, the first archive dated strictly after it (NaT if none).

    A record posted on an archive's own date goes to the next archive (see the module
    docstring). Missing posting dates give NaT.
    """
    dates = np.array(sorted(pd.to_datetime(list(archive_dates))), dtype="datetime64[ns]")
    p = pd.to_datetime(posted).to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(dates, p, side="right")
    valid = ~np.isnat(p) & (idx < len(dates))
    result = np.full(len(p), np.datetime64("NaT"), dtype="datetime64[ns]")
    result[valid] = dates[idx[valid]]
    return pd.Series(result, index=posted.index, name="archive_date")


def match_trials(
    cohort: pd.DataFrame, archive_dates: Sequence[str | date], roles: Sequence[str] = MATCH_ROLES
) -> pd.DataFrame:
    """The archive match: one row per cohort trial in `roles`, keyed on nct_id.

    archive_date is the first archive strictly after study_first_posted_date, and
    lag_days the days between them; both are null for a trial posted after the last
    archive in the catalog.
    """
    rows = cohort.loc[cohort["role"].isin(roles), ["nct_id", "role", "study_first_posted_date"]]
    archive = first_archive_after(rows["study_first_posted_date"], archive_dates)
    lag = (archive - pd.to_datetime(rows["study_first_posted_date"])).dt.days
    out = pd.DataFrame(
        {
            "nct_id": rows["nct_id"].astype("string"),
            "role": rows["role"].astype("string"),
            "archive_date": archive,
            "lag_days": lag.astype("Int64"),
        }
    )
    return out.sort_values("nct_id").reset_index(drop=True)


def validate_match(
    match: pd.DataFrame,
    cohort: pd.DataFrame,
    archive_dates: Sequence[str | date],
    roles: Sequence[str] = MATCH_ROLES,
) -> list[str]:
    """Ways the match table breaks its contract (empty list if none).

    Columns are exactly MATCH_COLUMNS with the expected types; every cohort trial in
    `roles` appears once and no other trial does; archive_date is a catalog date and
    null exactly when lag_days is; lag_days is positive (strictly after posting).
    """
    problems = []
    if tuple(match.columns) != MATCH_COLUMNS:
        return [f"columns are {list(match.columns)}, expected {list(MATCH_COLUMNS)}"]
    t = pd.api.types
    if not t.is_datetime64_any_dtype(match["archive_date"]):
        problems.append("archive_date is not a date column")
    if not t.is_integer_dtype(match["lag_days"]):
        problems.append("lag_days is not an integer column")
    if problems:
        return problems
    if match["nct_id"].duplicated().any():
        problems.append("nct_id is not unique")
    want = set(cohort.loc[cohort["role"].isin(roles), "nct_id"])
    got = set(match["nct_id"])
    if want != got:
        problems.append(f"trials differ from the cohort's {list(roles)}: {len(want - got)} missing, {len(got - want)} extra")
    if not set(match["role"]) <= set(roles):
        problems.append(f"roles outside {list(roles)}")
    if (match["archive_date"].isna() != match["lag_days"].isna()).any():
        problems.append("archive_date and lag_days are not null together")
    known = set(pd.to_datetime(list(archive_dates)))
    if not set(match["archive_date"].dropna()) <= known:
        problems.append("archive_date values outside the catalog")
    if (match["lag_days"].dropna() <= 0).any():
        problems.append("lag_days not positive: an archive on or before first posting")
    return problems


def load_view_config(path: Path = VIEW_CONFIG_PATH) -> dict:
    """The archive view settings: version, match table, mapping version, delayed posting."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def current_match_table(path: Path = VIEW_CONFIG_PATH) -> str:
    """Name of the match table the extraction and the view follow (from the view config)."""
    return str(load_view_config(path)["match_table"])


def load_delayed_posting_threshold(path: Path = VIEW_CONFIG_PATH) -> int:
    """Days from registration to first posting above which a trial counts as delayed."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return int(raw["delayed_posting"]["threshold_days"])


def posting_lag(cohort: pd.DataFrame) -> pd.Series:
    """Days from registration (first submitted) to first posting, per cohort row."""
    return (pd.to_datetime(cohort["study_first_posted_date"])
            - pd.to_datetime(cohort["study_first_submitted_date"])).dt.days


def is_delayed(posting_lag_days: pd.Series, threshold_days: int) -> pd.Series:
    """True when posting came more than `threshold_days` after registration.

    Exactly `threshold_days` is not delayed. A missing lag (it cannot happen for cohort
    trials, which all have both dates) is left missing rather than guessed.
    """
    lag = posting_lag_days.astype("Int64")
    return (lag > threshold_days).astype("boolean")


def match_v2(match: pd.DataFrame, cohort: pd.DataFrame, threshold_days: int) -> pd.DataFrame:
    """Matching v2: the v1 match plus `posting_lag_days` and `delayed_posting`, keyed on nct_id."""
    lag = cohort.set_index("nct_id").pipe(posting_lag)
    out = match.copy()
    out["posting_lag_days"] = out["nct_id"].map(lag).astype("Int64")
    out["delayed_posting"] = is_delayed(out["posting_lag_days"], threshold_days)
    return out[list(MATCH_V2_COLUMNS)]


def validate_match_v2(match: pd.DataFrame, cohort: pd.DataFrame, archive_dates: Sequence[str | date],
                      threshold_days: int) -> list[str]:
    """v1's checks on the shared columns, plus the two new columns' types and consistency."""
    if tuple(match.columns) != MATCH_V2_COLUMNS:
        return [f"columns are {list(match.columns)}, expected {list(MATCH_V2_COLUMNS)}"]
    problems = validate_match(match[list(MATCH_COLUMNS)], cohort, archive_dates)
    if not pd.api.types.is_integer_dtype(match["posting_lag_days"]):
        problems.append("posting_lag_days is not an integer column")
    elif match["posting_lag_days"].isna().any() or (match["posting_lag_days"] < 0).any():
        problems.append("posting_lag_days missing or negative")
    elif (match["delayed_posting"].to_numpy(dtype=bool)
          != (match["posting_lag_days"] > threshold_days).to_numpy(dtype=bool)).any():
        problems.append("delayed_posting does not follow the threshold")
    return problems


def first_archive_holding(
    nct_ids: pd.Series,
    posted: pd.Series,
    archive_dates: Sequence[str | date],
    holds: Callable[[str], set[str]],
) -> pd.DataFrame:
    """Matching v3 for each trial: the first archive strictly after posting that holds its record.

    `holds(date)` returns the nct_ids in one archive (ISO date). Archives are visited in
    date order, and an archive is looked up only while some trial is still waiting for
    it (posted before its date and not yet found), so archives no trial can use are
    never read. Returns, on `posted`'s index: `strict_archive_date` (the first archive
    strictly after posting, as v1 and v2), `archive_date` (the first of those from
    `strict_archive_date` on that holds the record), `archives_skipped` (how many
    archives in between lacked it) and `match_status`.
    """
    dates = sorted(pd.to_datetime(list(archive_dates)))
    strict = first_archive_after(posted, dates)
    ids = nct_ids.astype("string")
    archive = pd.Series(pd.NaT, index=posted.index, dtype="datetime64[ns]")
    skipped = pd.Series(pd.NA, index=posted.index, dtype="Int64")
    pending = strict.notna()
    position = {d: i for i, d in enumerate(dates)}
    for d in dates:
        waiting = pending & (strict <= d)
        if not waiting.any():
            continue
        found = waiting & ids.isin(holds(d.strftime("%Y-%m-%d")))
        archive[found] = d
        skipped[found] = [position[d] - position[s] for s in strict[found]]
        pending &= ~found
    status = pd.Series("matched", index=posted.index, dtype="string")
    status[strict.isna()] = "no_archive_in_range"
    status[pending] = "not_in_any_archive"
    return pd.DataFrame({"strict_archive_date": strict, "archive_date": archive,
                         "archives_skipped": skipped, "match_status": status})


def match_v3(match_v2_table: pd.DataFrame, cohort: pd.DataFrame, archive_dates: Sequence[str | date],
             holds: Callable[[str], set[str]]) -> pd.DataFrame:
    """Matching v3: v2's rows with archive_date and lag_days from the first archive holding the record.

    `posting_lag_days` and `delayed_posting` are carried over from v2 unchanged (they
    depend on registry dates, not on the archive).
    """
    posted = match_v2_table["nct_id"].map(cohort.set_index("nct_id")["study_first_posted_date"])
    m = first_archive_holding(match_v2_table["nct_id"], pd.to_datetime(posted), archive_dates, holds)
    out = match_v2_table.copy()
    out["strict_archive_date"] = m["strict_archive_date"]
    out["archive_date"] = m["archive_date"]
    out["lag_days"] = (m["archive_date"] - pd.to_datetime(posted)).dt.days.astype("Int64")
    out["archives_skipped"] = m["archives_skipped"]
    out["match_status"] = m["match_status"]
    return out[list(MATCH_V3_COLUMNS)]


def validate_match_v3(match: pd.DataFrame, cohort: pd.DataFrame, archive_dates: Sequence[str | date],
                      threshold_days: int) -> list[str]:
    """v2's checks on v2's columns, plus the v3 columns' consistency.

    strict_archive_date is the strictly-after archive; archive_date is on or after it;
    archives_skipped counts the catalog archives between them; match_status agrees with
    which dates are present.
    """
    if tuple(match.columns) != MATCH_V3_COLUMNS:
        return [f"columns are {list(match.columns)}, expected {list(MATCH_V3_COLUMNS)}"]
    problems = validate_match_v2(match[list(MATCH_V2_COLUMNS)], cohort, archive_dates, threshold_days)
    if not pd.api.types.is_integer_dtype(match["archives_skipped"]):
        problems.append("archives_skipped is not an integer column")
    if not set(match["match_status"].dropna()) <= set(MATCH_STATUSES) or match["match_status"].isna().any():
        problems.append(f"match_status outside {list(MATCH_STATUSES)}")
    if problems:
        return problems
    posted = pd.to_datetime(match["nct_id"].map(cohort.set_index("nct_id")["study_first_posted_date"]))
    expected_strict = first_archive_after(posted, archive_dates)
    same = (match["strict_archive_date"] == expected_strict) | (match["strict_archive_date"].isna() & expected_strict.isna())
    if not same.all():
        problems.append("strict_archive_date is not the first archive strictly after first posting")
    if (match["archive_date"] < match["strict_archive_date"]).any():
        problems.append("archive_date before strict_archive_date")
    status = match["match_status"]
    if ((status == "matched") != match["archive_date"].notna()).any():
        problems.append("archive_date present exactly when match_status is matched: violated")
    if ((status == "no_archive_in_range") != match["strict_archive_date"].isna()).any():
        problems.append("no_archive_in_range must mean no archive strictly after first posting")
    if ((status == "matched") != match["archives_skipped"].notna()).any():
        problems.append("archives_skipped present exactly when matched: violated")
    dates = sorted(pd.to_datetime(list(archive_dates)))
    pos = {d: i for i, d in enumerate(dates)}
    m = match[status == "matched"]
    gap = [pos[a] - pos[s] for a, s in zip(m["archive_date"], m["strict_archive_date"], strict=True)]
    if list(m["archives_skipped"]) != gap:
        problems.append("archives_skipped does not count the archives between the two dates")
    return problems


def v3_change_summary(v3: pd.DataFrame) -> pd.DataFrame:
    """By role: trials whose archive moved under v3, and what is left unmatched (counts only)."""
    moved = v3["archives_skipped"].fillna(0) > 0
    g = v3.assign(moved=moved).groupby("role")
    out = pd.DataFrame({
        "trials": g.size(),
        "matched (v3)": g["match_status"].apply(lambda s: int((s == "matched").sum())),
        "archive moved": g["moved"].sum().astype(int),
        "no_archive_in_range": g["match_status"].apply(lambda s: int((s == "no_archive_in_range").sum())),
        "not_in_any_archive": g["match_status"].apply(lambda s: int((s == "not_in_any_archive").sum())),
    })
    out.loc["total"] = out.sum()
    return out


def moved_by_strict_archive(v3: pd.DataFrame) -> pd.DataFrame:
    """Per strictly-after archive: trials it would have served, and how many moved to a later one."""
    m = v3.dropna(subset=["strict_archive_date"])
    g = m.assign(moved=m["archives_skipped"].fillna(0) > 0).groupby("strict_archive_date")
    out = pd.DataFrame({"strict_matched": g.size(), "moved": g["moved"].sum().astype(int)})
    out = out[out["moved"] > 0]
    out.index = out.index.strftime("%Y-%m-%d")
    return out.rename_axis("strictly-after archive")


def posting_lag_table(cohort: pd.DataFrame) -> pd.DataFrame:
    """Registration-to-posting lag by role (all cohort roles): quantiles in days."""
    lag = posting_lag(cohort).astype(float)
    g = lag.groupby(cohort["role"])
    q = g.quantile([0.5, 0.75, 0.9, 0.95, 0.97, 0.99]).unstack()
    q.columns = [f"p{int(c * 100)}" for c in q.columns]
    q.insert(0, "n", g.size())
    q["max"] = g.max()
    total = pd.DataFrame([{"n": len(lag), **{f"p{int(c * 100)}": lag.quantile(c) for c in (0.5, 0.75, 0.9, 0.95, 0.97, 0.99)},
                           "max": lag.max()}], index=pd.Index(["all"], name="role"))
    return pd.concat([q, total])


def flagged_by_threshold(cohort: pd.DataFrame, thresholds: Sequence[int] = POSTING_LAG_CANDIDATES) -> pd.DataFrame:
    """Trials posted more than t days after registration, by role, for each candidate t."""
    lag = posting_lag(cohort)
    rows = {f"> {t} days": lag.gt(t).groupby(cohort["role"]).sum() for t in thresholds}
    out = pd.DataFrame(rows).T
    out["all"] = out.sum(axis=1)
    out["all_share"] = out["all"] / len(cohort)
    return out


def lag_summary(match: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Lag from first posting to the matched archive (days): n, matched, median, p90, max."""
    g = match.assign(lag=match["lag_days"].astype("float")).groupby(by)
    return pd.DataFrame(
        {
            "n": g.size(),
            "matched": g["archive_date"].count(),
            "lag_median": g["lag"].median(),
            "lag_p90": g["lag"].quantile(0.9),
            "lag_max": g["lag"].max(),
        }
    )


def served_counts(match: pd.DataFrame) -> pd.DataFrame:
    """Trials served by each archive (the archive is their first), by role."""
    counts = pd.crosstab(match["archive_date"], match["role"])
    counts["total"] = counts.sum(axis=1)
    counts.index = counts.index.strftime("%Y-%m-%d")
    return counts


def posted_on_archive_date(posted: pd.Series, archive_dates: Sequence[str | date]) -> int:
    """How many trials were first posted on the date of some archive."""
    return int(pd.to_datetime(posted).isin(pd.to_datetime(list(archive_dates))).sum())


def set_needed(archives: Sequence[Archive], match: pd.DataFrame) -> list[Archive]:
    """Mark each archive needed when it serves at least one matched trial."""
    served = match["archive_date"].dropna().dt.strftime("%Y-%m-%d").value_counts()
    return [replace(a, serves=int(served.get(a.date, 0)), needed=bool(served.get(a.date, 0) > 0)) for a in archives]


def md(frame: pd.DataFrame, floatfmt: str = ".0f") -> str:
    frame = frame.reset_index()
    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def report(strict: pd.DataFrame, cohort: pd.DataFrame, archives: Sequence[Archive], snapshot: str,
           threshold_days: int | None = None, v3: pd.DataFrame | None = None) -> str:
    """Aggregate match statistics for docs/archive_matching.md (dates only, no labels).

    `strict` is the strictly-after match (v1/v2). With `v3`, the matched archive, lag,
    served counts and needed archives are v3's, and a section compares the two rules,
    with lag reported separately for trials whose archive moved.
    """
    dates = [a.date for a in archives]
    match = v3[list(MATCH_COLUMNS)] if v3 is not None else strict
    m = match.merge(cohort[["nct_id", "registration_year", "study_first_posted_date",
                            "study_first_submitted_date"]], on="nct_id")
    reg_lag = (m["archive_date"] - m["study_first_submitted_date"]).dt.days
    in_roles = cohort["role"].isin(MATCH_ROLES)
    on_date = posted_on_archive_date(cohort.loc[in_roles, "study_first_posted_date"], dates)
    no_range = int(strict["archive_date"].isna().sum())
    after_covid = m.loc[m["archive_date"] >= COVID_START]
    needed = [a for a in archives if a.needed]
    needed_pre = [a for a in needed if pd.Timestamp(a.date) < COVID_START]
    needed_post = [a for a in needed if pd.Timestamp(a.date) >= COVID_START]

    def size(xs: Sequence[Archive]) -> float:
        return sum(listed_size_bytes(a.listed_size) for a in xs) / 1024**3

    served = served_counts(match)
    rule = ("the first archive dated strictly after its `study_first_posted_date` that holds its record (by "
            "`nct_id` in the archive's `studies` table; matching v3, `archive_match_v3`)"
            if v3 is not None else "the first archive dated strictly after its `study_first_posted_date`")

    out = [
        "# Archive matching (generated)\n",
        (f"Cohort table from snapshot {snapshot}; catalog `configs/archives.yaml` ({len(archives)} archives, "
         f"{archives[0].date} to {archives[-1].date}). Rule: each `heldout` and `drift_dev` trial is matched to "
         f"{rule}. Lag is days from first posting to that archive. Posting dates, archive dates and record "
         "presence only; no labels or field values. Generated by `trial_termination_risk.archives.catalog`; "
         "do not edit by hand.\n"),
        (f"Trials matched: {int(m['archive_date'].notna().sum())} of {len(m)}; with no archive in range "
         f"(posted on or after the last archive): {no_range}"
         + (f"; in range but in no archive: {int((v3['match_status'] == 'not_in_any_archive').sum())}"
            if v3 is not None else "") + ".\n"),
        f"Trials posted on an archive's own date (sent to the next archive at least): {on_date}.\n",
        (f"Trials whose matched archive is on or after {COVID_START.date()}: {len(after_covid)} "
         f"({', '.join(f'{r}: {n}' for r, n in after_covid['role'].value_counts().sort_index().items()) or 'none'}).\n"),
    ]
    if v3 is not None:
        moved = v3[v3["archives_skipped"].fillna(0) > 0]
        stay = v3[(v3["match_status"] == "matched") & (v3["archives_skipped"] == 0)]
        lag_split = pd.concat([
            lag_summary(stay.assign(group="archive unchanged"), ["role", "group"]),
            lag_summary(moved.assign(group="archive moved"), ["role", "group"]),
        ]).sort_index()
        out += [
            ("## Strictly-after (v2) against membership (v3)\n\n"
             "A trial's archive moves when the strictly-after archive lacks its record. Counts by role:\n\n"
             + md(v3_change_summary(v3)) + "\n"),
            "Trials moved, by the archive strictly-after would have used:\n\n" + md(moved_by_strict_archive(v3)) + "\n",
            ("Archives skipped per moved trial: "
             + (", ".join(f"{k}: {v}" for k, v in moved["archives_skipped"].value_counts().sort_index().items())
                or "none") + ".\n"),
            ("Lag from first posting to the matched archive (v3), trials whose archive moved against the rest "
             "(days):\n\n" + md(lag_split) + "\n"),
            ("Lag under strictly-after (v2), for comparison:\n\n" + md(lag_summary(strict, "role")) + "\n"),
        ]
    out += [
        "## Lag by role (days, first posting to archive)\n\n" + md(lag_summary(match, "role")) + "\n",
        "## Lag by role and registration year\n\n" + md(lag_summary(m, ["role", "registration_year"])) + "\n",
        "## Lag from registration (first submitted) to archive, by role\n\n"
        + md(lag_summary(m.assign(lag_days=reg_lag.astype("Int64")), "role")) + "\n",
        "## Trials served by each archive\n\n" + md(served) + "\n",
        ("## Archives needed\n\n"
        f"{len(needed)} archives serve at least one trial; total listed size {size(needed):.1f} GiB. "
        f"Before {COVID_START.date()}: {len(needed_pre)} archives, {size(needed_pre):.1f} GiB. "
        f"On or after it: {len(needed_post)} archives, {size(needed_post):.1f} GiB.\n"),
        md(pd.DataFrame([{"archive": a.date, "aact_id": a.aact_id, "listed_size": a.listed_size,
                          "serves": a.serves, "downloaded": a.downloaded} for a in needed]).set_index("archive"))
        + "\n",
        ("## Registration to first posting (all cohort roles; delayed-posting flag)\n\n"
        "Days from `study_first_submitted_date` to `study_first_posted_date`. A trial posted long after "
        "registration has an archive copy far from registration. "
        + (f"Matching v2 and v3 flag `delayed_posting` above {threshold_days} days (threshold approved in "
           "`configs/archive_view_v2.yaml`). " if threshold_days is not None else "")
        + "Dates only.\n"),
        md(posting_lag_table(cohort)) + "\n",
        "Trials over each candidate threshold, by role:\n",
        md(flagged_by_threshold(cohort).rename_axis("threshold"), ".3f") + "\n",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Update the archive catalog and match 2017-2019 trials to archives.")
    parser.add_argument("--from-list", type=Path, help="seed the catalog from AACT's archive list (CSV)")
    parser.add_argument("--snapshot", help="snapshot date of the cohort table, YYYY-MM-DD (default: the split's)")
    args = parser.parse_args()
    snapshot = args.snapshot or load_split().snapshot_date

    archives = read_archive_list(args.from_list) if args.from_list else load_catalog()
    if args.from_list and CATALOG_PATH.exists():
        # Keep download records already in the catalog; the list only adds archives.
        known = {a.date: a for a in load_catalog()}
        archives = [known.get(a.date, a) for a in archives]
    dates = [a.date for a in archives]

    cohort = load_cohort_table(snapshot)
    match = match_trials(cohort, dates)
    problems = validate_match(match, cohort, dates)
    if problems:
        raise SystemExit("archive match breaks its contract; nothing written:\n- " + "\n- ".join(problems))
    dest = derived_dir() / f"{MATCH_TABLE}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    match.to_parquet(dest, index=False)

    threshold = load_delayed_posting_threshold()
    v2 = match_v2(match, cohort, threshold)
    problems = validate_match_v2(v2, cohort, dates, threshold)
    if problems:
        raise SystemExit("archive match v2 breaks its contract; v2 not written:\n- " + "\n- ".join(problems))
    dest_v2 = derived_dir() / f"{MATCH_TABLE_V2}.parquet"
    v2.to_parquet(dest_v2, index=False)

    # Matching v3 reads each archive's record index (studies.txt unpacked once per
    # archive, then cached beside the zip), so it needs the zips on disk.

    v3 = match_v3(v2, cohort, dates, cached_lookup())
    problems = validate_match_v3(v3, cohort, dates, threshold)
    if problems:
        raise SystemExit("archive match v3 breaks its contract; v3 not written:\n- " + "\n- ".join(problems))
    dest_v3 = derived_dir() / f"{MATCH_TABLE_V3}.parquet"
    v3.to_parquet(dest_v3, index=False)

    archives = refresh_downloads(set_needed(archives, v3))
    write_catalog(archives)
    text = report(match, cohort, archives, snapshot, threshold, v3)
    (DOCS_DIR / "archive_matching.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"\nWrote {dest}, {dest_v2}, {dest_v3}, {CATALOG_PATH} and {DOCS_DIR / 'archive_matching.md'}")


if __name__ == "__main__":
    main()

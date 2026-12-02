"""Matching v3 and the record index, on synthetic archives (no real archive needed).

Matching v3 sends a trial to the first archive strictly after its first posting that
holds its record. Cases: the first archive holds it (no change from v2); the first lacks
it and a later one holds it; none holds it; no archive after posting; a record posted on
an archive's own date that the archive happens to hold (still strictly after). Plus the
v3 table's contract, lazy archive lookup, and the cached record index.
"""

import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.archives import catalog, record_index
from trial_termination_risk.data.cohort_table import cohort_table_path
from trial_termination_risk.data.split import load_split
from trial_termination_risk.paths import derived_dir

DATES = ["2017-02-18", "2017-03-09", "2017-04-03"]
FIXTURE = Path(__file__).parent / "fixtures" / "archive_legacy"

# Which records each synthetic archive holds.
HOLDS = {
    "2017-02-18": {"NCT1", "NCT5"},
    "2017-03-09": {"NCT1", "NCT2", "NCT5"},
    "2017-04-03": {"NCT1", "NCT2", "NCT5", "NCT6"},
}


@pytest.fixture
def cohort():
    return pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3", "NCT4", "NCT5", "NCT6", "NCT9"],
        "role": ["heldout", "heldout", "heldout", "drift_dev", "drift_dev", "heldout", "train"],
        "registration_year": [2017, 2017, 2017, 2019, 2017, 2017, 2014],
        "study_first_submitted_date": pd.to_datetime(
            ["2017-02-01", "2017-02-05", "2017-02-06", "2017-04-01", "2017-02-10", "2017-01-02", "2014-01-01"]),
        "study_first_posted_date": pd.to_datetime(
            ["2017-02-10", "2017-02-12", "2017-02-13", "2017-04-05", "2017-02-18", "2017-01-03", "2014-01-05"]),
    })


def _v3(cohort, holds=HOLDS.__getitem__, threshold=60):
    v2 = catalog.match_v2(catalog.match_trials(cohort, DATES), cohort, threshold)
    return catalog.match_v3(v2, cohort, DATES, holds), v2


def test_first_archive_holding_the_record(cohort):
    v3, v2 = _v3(cohort)
    by = v3.set_index("nct_id")
    # Held by its strictly-after archive: unchanged from v2.
    assert by.loc["NCT1", "archive_date"] == pd.Timestamp("2017-02-18") and by.loc["NCT1", "archives_skipped"] == 0
    # First archive lacks it, the next holds it.
    assert by.loc["NCT2", "strict_archive_date"] == pd.Timestamp("2017-02-18")
    assert by.loc["NCT2", "archive_date"] == pd.Timestamp("2017-03-09")
    assert by.loc["NCT2", "archives_skipped"] == 1 and by.loc["NCT2", "lag_days"] == 25
    # Two archives lack it, the third holds it.
    assert by.loc["NCT6", "archive_date"] == pd.Timestamp("2017-04-03") and by.loc["NCT6", "archives_skipped"] == 2
    # In range, but no archive holds it.
    assert by.loc["NCT3", "match_status"] == "not_in_any_archive"
    assert pd.isna(by.loc["NCT3", "archive_date"]) and pd.isna(by.loc["NCT3", "lag_days"])
    assert by.loc["NCT3", "strict_archive_date"] == pd.Timestamp("2017-02-18")
    # Posted after the last archive.
    assert by.loc["NCT4", "match_status"] == "no_archive_in_range" and pd.isna(by.loc["NCT4", "strict_archive_date"])
    # Posted on an archive's own date: that archive is never used, even though it holds the record.
    assert by.loc["NCT5", "archive_date"] == pd.Timestamp("2017-03-09") and by.loc["NCT5", "archives_skipped"] == 0
    # v2's columns other than archive_date and lag_days are carried over unchanged.
    assert v3["posting_lag_days"].equals(v2["posting_lag_days"])
    assert v3["delayed_posting"].equals(v2["delayed_posting"])
    assert list(v3.columns) == list(catalog.MATCH_V3_COLUMNS)
    assert catalog.validate_match_v3(v3, cohort, DATES, 60) == []


def test_archives_are_looked_up_only_while_a_trial_waits():
    posted = pd.Series(pd.to_datetime(["2017-02-10", "2017-02-11"]))
    calls = []

    def holds(d):
        calls.append(d)
        return {"NCT1", "NCT2"}

    m = catalog.first_archive_holding(pd.Series(["NCT1", "NCT2"]), posted, DATES, holds)
    assert calls == ["2017-02-18"]  # both found in the first archive; the later ones are never read
    assert (m["match_status"] == "matched").all()


def test_lookup_skips_archives_before_any_waiting_trial():
    calls = []
    m = catalog.first_archive_holding(pd.Series(["NCT1"]), pd.Series(pd.to_datetime(["2017-03-20"])), DATES,
                                      lambda d: calls.append(d) or {"NCT1"})
    assert calls == ["2017-04-03"] and m.loc[0, "archives_skipped"] == 0


@pytest.mark.parametrize("breakage", ["skipped", "status", "strict", "before", "columns"])
def test_validate_match_v3_catches_breaks(cohort, breakage):
    v3, _ = _v3(cohort)
    bad = v3.copy()
    i = bad.index[bad["nct_id"] == "NCT2"][0]
    if breakage == "skipped":
        bad.loc[i, "archives_skipped"] = 0
    elif breakage == "status":
        bad.loc[i, "match_status"] = "not_in_any_archive"
    elif breakage == "strict":
        bad.loc[i, "strict_archive_date"] = pd.Timestamp("2017-03-09")
    elif breakage == "before":
        bad.loc[i, "archive_date"] = pd.Timestamp("2017-02-18")
        bad.loc[i, "strict_archive_date"] = pd.Timestamp("2017-03-09")
    elif breakage == "columns":
        bad = bad.drop(columns="match_status")
    assert catalog.validate_match_v3(bad, cohort, DATES, 60)


def test_change_summaries(cohort):
    v3, _ = _v3(cohort)
    s = catalog.v3_change_summary(v3)
    assert s.loc["heldout", "archive moved"] == 2 and s.loc["heldout", "not_in_any_archive"] == 1
    assert s.loc["drift_dev", "no_archive_in_range"] == 1 and s.loc["total", "trials"] == 6
    moved = catalog.moved_by_strict_archive(v3)
    # NCT1, 2, 3 and 6 would all use 2017-02-18 under strictly-after; NCT2 and NCT6 move.
    assert list(moved.index) == ["2017-02-18"]
    assert moved.loc["2017-02-18", "strict_matched"] == 4 and moved.loc["2017-02-18", "moved"] == 2


def test_report_has_the_v3_section(cohort):
    v3, v2 = _v3(cohort)
    archives = [catalog.Archive(date=d, aact_id=i, listed_size="600 MB", listed_text_files=52, url="u",
                                needed=True, serves=1) for i, d in enumerate(DATES)]
    text = catalog.report(v2[list(catalog.MATCH_COLUMNS)], cohort, archives, "2026-11-01", 60, v3)
    assert "Strictly-after (v2) against membership (v3)" in text and "archive moved" in text


# --- Record index (one archive's set of nct_ids, cached) ------------------------------

def _zip(folder: Path, extra_row: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "export.zip"
    with zipfile.ZipFile(path, "w") as zf:
        text = (FIXTURE / "studies.txt").read_text(encoding="utf-8") + extra_row
        zf.writestr("studies.txt", text)
        zf.writestr("sponsors.txt", (FIXTURE / "sponsors.txt").read_text(encoding="utf-8"))
    return path


def test_record_index_reads_ids_and_caches(tmp_path, monkeypatch):
    folder = tmp_path / "20170218"
    _zip(folder)
    ids = record_index.archive_nct_ids("2017-02-18", folder)
    assert ids == {"NCT90000001", "NCT90000002", "NCT90000003"}
    cache = folder / record_index.INDEX_FOLDER
    assert json.loads((cache / record_index.SOURCE_FILE).read_text())["zip_file"] == "export.zip"
    assert not [p for p in folder.iterdir() if p.name.startswith("_unpacked_")]  # temporary text removed

    monkeypatch.setattr(record_index, "read_nct_ids", lambda p: pytest.fail("cache not used"))
    assert record_index.archive_nct_ids("2017-02-18", folder) == ids


def test_record_index_rebuilds_when_the_zip_changes(tmp_path):
    folder = tmp_path / "20170218"
    _zip(folder)
    record_index.archive_nct_ids("2017-02-18", folder)
    first_line = (FIXTURE / "studies.txt").read_text(encoding="utf-8").splitlines()[1]
    _zip(folder, first_line.replace("NCT90000001", "NCT90000009") + "\n")
    assert "NCT90000009" in record_index.archive_nct_ids("2017-02-18", folder)


def test_cached_lookup_loads_each_archive_once():
    calls = []
    holds = record_index.cached_lookup(lambda d: calls.append(d) or {"X"})
    holds("2017-02-18"), holds("2017-02-18"), holds("2017-03-09")
    assert calls == ["2017-02-18", "2017-03-09"]


def test_committed_view_config_names_v3():
    cfg = catalog.load_view_config()
    assert cfg["match_table"] == catalog.MATCH_TABLE_V3 and cfg["status"] == "approved"
    assert cfg["delayed_posting"]["status"] == "approved" and catalog.load_delayed_posting_threshold() == 60


def test_built_match_v3_meets_its_contract():
    """Data-dependent: the written match v3 against the built cohort table and catalog."""
    snapshot = load_split().snapshot_date
    path = derived_dir() / f"{catalog.MATCH_TABLE_V3}.parquet"
    if not (path.exists() and cohort_table_path(snapshot).exists()):
        pytest.skip("archive match v3 or cohort table not built")
    cohort = pd.read_parquet(cohort_table_path(snapshot))
    dates = [a.date for a in catalog.load_catalog()]
    match = pd.read_parquet(path)
    assert catalog.validate_match_v3(match, cohort, dates, catalog.load_delayed_posting_threshold()) == []

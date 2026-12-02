"""Extraction tests on a synthetic legacy archive (tests/fixtures/archive_legacy/).

The fixture uses the 2017-02-18 archive's layout: `first_received_date` instead of
`study_first_submitted_date`, Title Case values, month-only dates on the 1st, masking
as old wording or a role list, and no `is_fda_regulated_device` column. Checks the row
filter, the column selection, renames and value mapping through the mapping, and the
fixed layout (a missing column is written as NULL and reported). Then the incremental
runner on a synthetic zip: skip when current, re-extract when the mapping or the trial
set changes, stop on an unmapped value without touching an earlier extraction, and
leave nothing behind but the zip (unchanged) and the extraction.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.archives import extract, mapping, unpack

FIXTURE = Path(__file__).parent / "fixtures" / "archive_legacy"
WANTED = ["NCT90000001", "NCT90000002"]


@pytest.fixture(scope="module")
def extracted(tmp_path_factory):
    dest = tmp_path_factory.mktemp("extracted")
    stats = extract.extract_archive("2017-02-18", WANTED, FIXTURE, dest)
    tables = {t: pd.read_parquet(dest / f"{t}.parquet") for t in extract.TABLE_COLUMNS}
    return stats, tables


def test_only_wanted_trials_are_kept(extracted):
    stats, tables = extracted
    for name, df in tables.items():
        assert set(df["nct_id"]) <= set(WANTED), name
    assert stats["trials_in_archive"] == 2 and stats["trials_missing_from_archive"] == 0
    assert stats["tables"]["sponsors"]["rows"] == 3
    assert stats["tables"]["facilities"]["rows"] == 1


def test_columns_are_selected_and_renamed(extracted):
    stats, tables = extracted
    studies = tables["studies"]
    expected = list(extract.TABLE_COLUMNS["studies"]) + [
        "start_date_month_only", "primary_completion_date_month_only", "completion_date_month_only",
        "archive_date", "mapping_version",
    ]
    assert list(studies.columns) == expected
    for dropped in ("first_received_date", "brief_title", "why_stopped", "start_month_year"):
        assert dropped not in studies
    # Absent from this archive: written as NULL so every archive has one layout, and reported.
    assert studies["is_fda_regulated_device"].isna().all()
    assert stats["tables"]["studies"]["missing_columns"] == ["is_fda_regulated_device"]
    assert "criteria" in tables["eligibilities"]


def test_values_are_mapped(extracted):
    _, t = extracted
    s = t["studies"].set_index("nct_id")
    assert s.loc["NCT90000002", "phase"] == "PHASE2/PHASE3"
    assert s.loc["NCT90000001", "enrollment_type"] == "ESTIMATED"
    assert s.loc["NCT90000001", "study_first_submitted_date"] == pd.Timestamp("2017-01-10")
    assert s.loc["NCT90000001", "start_date"] == pd.Timestamp("2017-03-31")  # month-only, moved to month end
    assert s.loc["NCT90000002", "start_date"] == pd.Timestamp("2017-02-14")  # full date, unchanged
    assert s.loc["NCT90000001", "enrollment"] == 120
    d = t["designs"].set_index("nct_id")
    assert d.loc["NCT90000001", "masking"] == "QUADRUPLE"
    assert d.loc["NCT90000002", "masking"] == "DOUBLE"
    assert set(t["sponsors"]["agency_class"]) == {"INDUSTRY", "FED"}
    assert sorted(t["countries"]["removed"]) == ["f", "t"]
    e = t["eligibilities"].set_index("nct_id")
    assert pd.isna(e.loc["NCT90000001", "maximum_age"]) and e.loc["NCT90000002", "healthy_volunteers"] == "t"
    assert (t["studies"]["mapping_version"] == mapping.MAPPING_VERSION).all()
    assert (t["studies"]["archive_date"] == pd.Timestamp("2017-02-18")).all()


def test_unmapped_value_stops_extraction(tmp_path):
    folder = tmp_path / "archive"
    folder.mkdir()
    for p in FIXTURE.glob("*.txt"):
        (folder / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    designs = folder / "designs.txt"
    designs.write_text(designs.read_text(encoding="utf-8").replace("Non-Randomized", "Random Sample"), encoding="utf-8")
    with pytest.raises(mapping.UnmappedValues):
        extract.extract_archive("2017-02-18", WANTED, folder, tmp_path / "out")


def test_design_outcomes_keep_only_the_outcome_type(extracted):
    stats, tables = extracted
    o = tables["design_outcomes"]
    # No measure, time frame, population or description text leaves the archive.
    assert list(o.columns) == ["nct_id", "outcome_type", "archive_date", "mapping_version"]
    assert sorted(o.loc[o["nct_id"] == "NCT90000001", "outcome_type"]) == ["other", "primary", "secondary",
                                                                            "secondary"]
    assert stats["tables"]["design_outcomes"] == {**stats["tables"]["design_outcomes"], "rows": 6, "trials": 2}


def test_unknown_outcome_type_stops_extraction(tmp_path):
    folder = tmp_path / "archive"
    folder.mkdir()
    for p in FIXTURE.glob("*.txt"):
        (folder / p.name).write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    outcomes = folder / "design_outcomes.txt"
    outcomes.write_text(outcomes.read_text(encoding="utf-8").replace("|other|", "|Other Pre-specified|"),
                        encoding="utf-8")
    with pytest.raises(mapping.UnmappedValues, match="outcome_type"):
        extract.extract_archive("2017-02-18", WANTED, folder, tmp_path / "out")


def test_select_columns_reads_old_names():
    read, missing = extract.select_columns("studies", ["nct_id", "first_received_date", "phase", "start_month_year"])
    assert "first_received_date" in read and "start_month_year" in read
    assert "study_first_submitted_date" not in missing and "enrollment" in missing


# --- The incremental runner (run_archive) on a synthetic zip --------------------------

DATE = "2017-02-18"


def _make_zip(folder: Path, edit: dict[str, tuple[str, str]] | None = None) -> Path:
    """A zip of the fixture tables in `folder`, optionally with one text replacement per table."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "20170218_pipe-delimited-export.zip"
    with zipfile.ZipFile(path, "w") as zf:
        for p in sorted(FIXTURE.glob("*.txt")):
            text = p.read_text(encoding="utf-8")
            if edit and p.stem in edit:
                text = text.replace(*edit[p.stem])
            zf.writestr(p.name, text)
        zf.writestr("keywords.txt", "id|nct_id|name\n")  # a table the view does not need
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def archive_root(tmp_path, monkeypatch):
    """Point the extraction at tmp_path/archives/<YYYYMMDD>/."""
    root = tmp_path / "archives"
    monkeypatch.setattr(extract, "archive_dir", lambda d: root / d.replace("-", ""))
    return root


def test_run_archive_is_incremental_and_cleans_up(archive_root):
    folder = archive_root / "20170218"
    zpath = _make_zip(folder)
    before = _digest(zpath)
    first = extract.run_archive(DATE, WANTED)
    assert first["status"] == "extracted"
    stats = json.loads((folder / "extracted" / extract.STATS_FILE).read_text(encoding="utf-8"))
    assert stats["status"] == "ok" and stats["mapping_version"] == mapping.MAPPING_VERSION
    assert stats["trial_set_sha256"] == extract.trial_set_digest(WANTED)
    # Only the zip and the extraction remain: no unpacked text, staging or temp folder.
    assert sorted(p.name for p in folder.iterdir()) == [zpath.name, "extracted"]
    assert sorted(p.name for p in (folder / "extracted").iterdir()) == sorted(extract.output_files())
    assert _digest(zpath) == before  # the zip is never modified

    mtimes = {p.name: p.stat().st_mtime_ns for p in (folder / "extracted").iterdir()}
    assert extract.run_archive(DATE, WANTED)["status"] == "skipped"  # same mapping, same trials
    assert {p.name: p.stat().st_mtime_ns for p in (folder / "extracted").iterdir()} == mtimes
    assert extract.run_archive(DATE, list(reversed(WANTED)))["status"] == "skipped"  # order does not matter

    assert extract.run_archive(DATE, [*WANTED, "NCT90000003"])["status"] == "extracted"  # trial set changed
    assert extract.run_archive(DATE, WANTED, force=True)["status"] == "extracted"


def test_old_mapping_version_is_re_extracted(archive_root):
    folder = archive_root / "20170218"
    _make_zip(folder)
    extract.run_archive(DATE, WANTED)
    stats_path = folder / "extracted" / extract.STATS_FILE
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    stats_path.write_text(json.dumps({**stats, "mapping_version": "archive_mapping_v1"}), encoding="utf-8")
    assert not extract.is_current(folder, WANTED)
    assert extract.run_archive(DATE, WANTED)["status"] == "extracted"


def test_unmapped_value_stops_the_archive_and_keeps_the_earlier_extraction(archive_root):
    folder = archive_root / "20170218"
    _make_zip(folder)
    extract.run_archive(DATE, WANTED)
    good = (folder / "extracted" / "studies.parquet").read_bytes()

    (folder / "20170218_pipe-delimited-export.zip").unlink()
    _make_zip(folder, {"designs": ("Non-Randomized", "Random Sample")})
    result = extract.run_archive(DATE, WANTED, force=True)
    assert result["status"] == "stopped"
    stop = json.loads((folder / extract.STOPPED_FILE).read_text(encoding="utf-8"))
    assert stop["unmapped"] == [{"table": "designs", "column": "allocation", "values": ["Random Sample"]}]
    assert (folder / "extracted" / "studies.parquet").read_bytes() == good  # earlier extraction untouched
    assert sorted(p.name for p in folder.iterdir()) == ["20170218_pipe-delimited-export.zip", "extract_stopped.json",
                                                       "extracted"]

    (folder / "20170218_pipe-delimited-export.zip").unlink()
    _make_zip(folder)
    assert extract.run_archive(DATE, WANTED, force=True)["status"] == "extracted"
    assert not (folder / extract.STOPPED_FILE).exists()  # cleared by the next good run


def test_stop_on_first_run_writes_no_extraction(archive_root):
    folder = archive_root / "20170218"
    _make_zip(folder, {"studies": ("Phase 2/Phase 3", "Phase Two/Three")})
    assert extract.run_archive(DATE, WANTED)["status"] == "stopped"
    assert not (folder / "extracted").exists()


def test_non_numeric_count_stops_the_archive(archive_root):
    folder = archive_root / "20170218"
    _make_zip(folder, {"studies": ("|120|Anticipated|", "|about 120|Anticipated|")})
    result = extract.run_archive(DATE, WANTED)
    assert result["status"] == "stopped" and "enrollment" in result["detail"]


def test_missing_zip_is_reported(archive_root):
    (archive_root / "20170218").mkdir(parents=True)
    assert extract.run_archive(DATE, WANTED)["status"] == "no_zip"


def test_unpack_reads_only_top_level_table_members(tmp_path):
    zpath = tmp_path / "a.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("studies.txt", "nct_id\nNCT1\n")
        zf.writestr("nested/sponsors.txt", "nct_id\nNCT1\n")
        zf.writestr("../designs.txt", "nct_id\nNCT1\n")
    with unpack.unpacked_tables(zpath, ["studies", "sponsors", "designs"], tmp_path) as folder:
        assert sorted(p.name for p in folder.iterdir()) == ["studies.txt"]
        assert folder.parent == tmp_path and folder.name.startswith(unpack.TMP_PREFIX)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.zip"]  # temp folder removed


def test_single_group_null_allocation_is_extracted_as_na(tmp_path):
    extract.extract_archive("2017-02-18", ["NCT90000003"], FIXTURE, tmp_path)
    designs = pd.read_parquet(tmp_path / "designs.parquet")
    assert designs["allocation"].tolist() == ["NA"]

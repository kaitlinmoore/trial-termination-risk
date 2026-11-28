"""Extraction tests on a synthetic legacy archive (tests/fixtures/archive_legacy/).

The fixture uses the 2017-02-18 archive's layout: `first_received_date` instead of
`study_first_submitted_date`, Title Case values, month-only dates on the 1st, masking
as old wording or a role list, and no `is_fda_regulated_device` column. Checks the row
filter, the column selection, renames and value mapping through the mapping, and the
fixed layout (a missing column is written as NULL and reported).
"""

from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.archives import extract, mapping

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


def test_select_columns_reads_old_names():
    read, missing = extract.select_columns("studies", ["nct_id", "first_received_date", "phase", "start_month_year"])
    assert "first_received_date" in read and "start_month_year" in read
    assert "study_first_submitted_date" not in missing and "enrollment" in missing

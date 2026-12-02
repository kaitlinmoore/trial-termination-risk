"""Archive-view tests: assembly from per-archive extractions, coverage reasons, schema check.

Three synthetic archives built from the legacy fixture: one extracts cleanly, one is
stopped by strict mapping, one is downloaded but not extracted. Coverage must give each
matched-role trial the right status and reason, and the schema check must pass on the
assembled view and catch each kind of break.
"""

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.archives import extract, mapping, view

FIXTURE = Path(__file__).parent / "fixtures" / "archive_legacy"
DATES = ["2017-02-18", "2017-03-09", "2017-04-03"]


def _zip(folder: Path, edit: tuple[str, str, str] | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "export.zip", "w") as zf:
        for p in FIXTURE.glob("*.txt"):
            text = p.read_text(encoding="utf-8")
            if edit and p.stem == edit[0]:
                text = text.replace(edit[1], edit[2])
            zf.writestr(p.name, text)


@pytest.fixture
def built(tmp_path, monkeypatch):
    root = tmp_path / "archives"

    def folder(d: str) -> Path:
        return root / d.replace("-", "")

    monkeypatch.setattr(extract, "archive_dir", folder)
    monkeypatch.setattr(view, "archive_dir", folder)
    match = pd.DataFrame({
        "nct_id": ["NCT90000001", "NCT90000002", "NCT90000003", "NCT90000004", "NCT90000005", "NCT90000006"],
        "role": ["heldout", "drift_dev", "drift_dev", "heldout", "drift_dev", "heldout"],
        "archive_date": pd.to_datetime(["2017-02-18", "2017-02-18", "2017-03-09", "2017-02-18", None, "2017-04-03"]),
        "lag_days": pd.array([5, 6, 7, 8, None, 9], dtype="Int64"),
        "posting_lag_days": pd.array([3, 90, 4, 5, 400, 6], dtype="Int64"),
        "delayed_posting": pd.array([False, True, False, False, True, False], dtype="boolean"),
    })
    _zip(folder("2017-02-18"))
    _zip(folder("2017-03-09"), ("designs", "3|NCT90000003||", "3|NCT90000003|Random Sample|"))
    _zip(folder("2017-04-03"))
    by_archive = extract.trials_by_archive(match)
    assert extract.run_archive("2017-02-18", by_archive["2017-02-18"])["status"] == "extracted"
    assert extract.run_archive("2017-03-09", by_archive["2017-03-09"])["status"] == "stopped"
    return view.assemble(match, DATES)


def test_coverage_status_and_reasons(built):
    _, cov = built
    c = cov.set_index("nct_id")
    assert list(cov.columns) == list(view.COVERAGE_COLUMNS)
    assert c.loc["NCT90000001", "status"] == "extracted" and pd.isna(c.loc["NCT90000001", "missing_reason"])
    assert c.loc["NCT90000002", "status"] == "extracted"
    assert c.loc["NCT90000003", "missing_reason"] == "archive_stopped"
    assert c.loc["NCT90000004", "missing_reason"] == "not_in_archive"
    assert c.loc["NCT90000005", "missing_reason"] == "no_archive_in_range"
    assert c.loc["NCT90000006", "missing_reason"] == "archive_not_extracted"
    s = view.coverage_summary(cov)
    assert s.loc["heldout", "matched"] == 3 and s.loc["heldout", "extracted"] == 1
    assert s.loc["drift_dev", "missing: no_archive_in_range"] == 1
    assert s.loc["drift_dev", "delayed_posting"] == 2 and s.loc["drift_dev", "extracted, not delayed"] == 0
    assert s.loc["total", "trials"] == 6


def test_view_layout_and_schema(built):
    tables, cov = built
    assert view.validate(tables, cov) == []
    assert set(tables["studies"]["nct_id"]) == {"NCT90000001", "NCT90000002"}
    for t, df in tables.items():
        assert list(df.columns) == view.view_columns(t)
        assert (df["mapping_version"] == mapping.MAPPING_VERSION).all()
    assert "criteria" in tables["eligibilities"] and "why_stopped" not in tables["studies"]


def test_write_and_load_round_trip(built, tmp_path, monkeypatch):
    tables, cov = built
    monkeypatch.setattr(view, "view_dir", lambda: tmp_path / "view")
    view.write_view(tables, cov)
    loaded, cov2 = view.load_archive_view()
    assert cov2.equals(cov)
    assert len(loaded["sponsors"]) == len(tables["sponsors"])


@pytest.mark.parametrize("breakage", ["duplicate", "wrong_archive", "vocabulary", "column", "orphan", "version"])
def test_schema_check_catches_breaks(built, breakage):
    tables, cov = built
    t = {k: v.copy() for k, v in tables.items()}
    if breakage == "duplicate":
        t["designs"] = pd.concat([t["designs"], t["designs"].iloc[:1]], ignore_index=True)
    elif breakage == "wrong_archive":
        t["sponsors"].loc[0, "archive_date"] = pd.Timestamp("2017-03-09")
    elif breakage == "vocabulary":
        t["studies"].loc[0, "phase"] = "Phase 2"
    elif breakage == "column":
        t["studies"] = t["studies"].drop(columns="enrollment")
    elif breakage == "orphan":
        t["countries"].loc[0, "nct_id"] = "NCT90000005"
    elif breakage == "version":
        t["interventions"]["mapping_version"] = "archive_mapping_v1"
    assert view.validate(t, cov)


def test_built_archive_view_meets_its_schema():
    """Data-dependent: the written archive view and its coverage pass the schema check."""
    if not (view.view_dir() / "coverage.parquet").exists():
        pytest.skip("archive view not built")
    tables, cov = view.load_archive_view()
    assert set(cov["role"]) <= {"heldout", "drift_dev"}
    assert len(tables["studies"]) == int((cov["status"] == "extracted").sum())


def test_match_version_on_every_row_and_in_coverage(built):
    tables, cov = built
    assert set(cov["match_version"]) == {view.current_match_table()}
    for df in tables.values():
        assert df["match_version"].isna().sum() == 0 and set(df["match_version"]) <= {view.current_match_table()}
    t = {k: v.copy() for k, v in tables.items()}
    t["studies"]["match_version"] = "archive_match_v2"
    assert any("match_version" in p for p in view.validate(t, cov))


def test_v3_match_status_gives_the_missing_reason(tmp_path, monkeypatch):
    """A trial that no archive in range holds is reported as such, not as `not_in_archive`."""
    monkeypatch.setattr(extract, "archive_dir", lambda d: tmp_path / d.replace("-", ""))
    monkeypatch.setattr(view, "archive_dir", lambda d: tmp_path / d.replace("-", ""))
    match = pd.DataFrame({
        "nct_id": ["NCT90000001", "NCT90000007", "NCT90000008"],
        "role": ["heldout", "heldout", "drift_dev"],
        "archive_date": pd.to_datetime(["2017-02-18", None, None]),
        "lag_days": pd.array([5, None, None], dtype="Int64"),
        "posting_lag_days": pd.array([3, 4, 5], dtype="Int64"),
        "delayed_posting": pd.array([False, False, False], dtype="boolean"),
        "strict_archive_date": pd.to_datetime(["2017-02-18", "2017-02-18", None]),
        "archives_skipped": pd.array([0, None, None], dtype="Int64"),
        "match_status": ["matched", "not_in_any_archive", "no_archive_in_range"],
    })
    _zip(tmp_path / "20170218")
    assert extract.run_archive("2017-02-18", ["NCT90000001"])["status"] == "extracted"
    tables, cov = view.assemble(match, ["2017-02-18"], "archive_match_v3")
    reasons = cov.set_index("nct_id")["missing_reason"]
    assert reasons["NCT90000007"] == "not_in_any_archive" and reasons["NCT90000008"] == "no_archive_in_range"
    assert pd.isna(reasons["NCT90000001"]) and view.validate(tables, cov) == []

"""Cohort-filter drift tests on fixtures: filter values, candidates, archive reading, both directions.

Synthetic trials with known filter values in two views: one that entered the filter
after registration (Phase 1/2 at posting, Phase 2 now), one that left it (industry at
posting, OTHER now), one that never passed, one that always passed. Plus reading the
filter fields from the legacy archive fixture through the strict mapping.
"""

from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.archives import cohort_drift as cd
from trial_termination_risk.data.cohort import CohortConfig
from trial_termination_risk.data.split import Band, SplitConfig, load_split

FIXTURE = Path(__file__).parent / "fixtures" / "archive_legacy"


@pytest.fixture
def rule():
    return CohortConfig(
        version="test", study_types=frozenset({"INTERVENTIONAL"}),
        phases=frozenset({"PHASE2", "PHASE2/PHASE3", "PHASE3"}), lead_sponsor_classes=frozenset({"INDUSTRY"}),
        registration_date_field="study_first_submitted_date", registered_on_or_after=pd.Timestamp("2008-01-01").date(),
        registered_before=None,
    )


def test_filter_values_canonicalize_both_views():
    v = cd.filter_values(pd.Series(["Interventional", "INTERVENTIONAL"]), pd.Series(["Phase 2/Phase 3", "EARLY_PHASE1"]),
                         pd.Series(["Industry", "OTHER_GOV"]))
    assert list(v["study_type"]) == ["INTERVENTIONAL", "INTERVENTIONAL"]
    assert list(v["phase"]) == ["PHASE2/PHASE3", "EARLYPHASE1"]
    assert list(v["lead_sponsor_class_coarse"]) == ["INDUSTRY", "OTHER"]


def test_filter_passes_per_field(rule):
    v = pd.DataFrame({"study_type": ["INTERVENTIONAL", "OBSERVATIONAL", None],
                      "phase": ["PHASE2", "PHASE2", "PHASE1/PHASE2"],
                      "lead_sponsor_class_coarse": ["INDUSTRY", "INDUSTRY", "OTHER"]})
    p = cd.filter_passes(v, rule)
    assert list(p["passes"]) == [True, False, False]
    assert list(p["study_type"]) == [True, False, False]  # NULL fails
    assert int((~p.loc[2, list(cd.FILTER_FIELDS)]).sum()) == 3


def test_candidates_are_every_latest_failure(rule):
    regs = pd.DataFrame({
        "nct_id": ["A", "B", "C", "D"],
        "study_type": ["INTERVENTIONAL", "INTERVENTIONAL", "OBSERVATIONAL", "INTERVENTIONAL"],
        "phase": ["PHASE2", "PHASE1", "NA", "PHASE3"],
        "lead_sponsor_class": ["INDUSTRY", "INDUSTRY", "OTHER", "OTHER"],
        "study_first_submitted_date": pd.to_datetime(["2019-01-02"] * 4),
        "study_first_posted_date": pd.to_datetime(["2019-01-05"] * 4),
    })
    c = cd.candidates(regs, rule).set_index("nct_id")
    assert list(c.index) == ["B", "C", "D"]  # A passes on its latest record, so it is in the cohort
    assert c.loc["B", "fails_latest"] == 1 and c.loc["C", "fails_latest"] == 3 and c.loc["D", "fails_latest"] == 1
    assert c.loc["D", "latest_lead_sponsor_class_coarse"] == "OTHER"


def test_read_archive_filter_values_from_the_legacy_fixture(rule):
    raw = cd.read_archive_filter_values(FIXTURE, ["NCT90000001", "NCT90000002", "NCT90000003", "NCT99999999"])
    assert list(raw.index) == ["NCT90000001", "NCT90000002", "NCT90000003"]  # absent ids simply missing
    assert list(raw["phase"]) == ["PHASE2", "PHASE2/PHASE3", "PHASE3"]
    assert set(raw["study_type"]) == {"INTERVENTIONAL"}
    assert set(raw["lead_sponsor_class"]) == {"INDUSTRY"}  # the collaborator row is not read as lead
    values = cd.filter_values(raw["study_type"], raw["phase"], raw["lead_sponsor_class"])
    assert cd.filter_passes(values, rule)["passes"].all()


def test_archive_values_for_reads_each_archive_once():
    calls = []

    def reader(d, ids):
        calls.append((d, ids))
        return pd.DataFrame({"study_type": "Interventional", "phase": "Phase 2", "lead_sponsor_class": "Industry"},
                            index=pd.Index(ids, name="nct_id"))

    match = pd.DataFrame({"nct_id": ["B", "A", "C"],
                          "archive_date": pd.to_datetime(["2019-02-01", "2019-02-01", "2019-03-01"])})
    v = cd.archive_values_for(match, reader)
    assert calls == [("2019-02-01", ["A", "B"]), ("2019-03-01", ["C"])]
    assert list(v.index) == ["A", "B", "C"] and set(v["phase"]) == {"PHASE2"}


def _views():
    ids = pd.Index(["IN", "OUT", "NEVER", "ALWAYS"], name="nct_id")
    archive = pd.DataFrame({"study_type": "INTERVENTIONAL",
                            "phase": ["PHASE1/PHASE2", "PHASE2", "PHASE1", "PHASE3"],
                            "lead_sponsor_class_coarse": ["INDUSTRY", "INDUSTRY", "INDUSTRY", "INDUSTRY"]}, index=ids)
    latest = archive.copy()
    latest.loc["IN", "phase"] = "PHASE2"
    latest.loc["OUT", "lead_sponsor_class_coarse"] = "OTHER"
    return archive, latest


def test_directions_and_driving_fields(rule):
    archive, latest = _views()
    pa, pl = cd.filter_passes(archive, rule), cd.filter_passes(latest, rule)
    entered = pl["passes"] & ~pa["passes"]
    left = pa["passes"] & ~pl["passes"]
    assert list(entered[entered].index) == ["IN"] and list(left[left].index) == ["OUT"]
    cin = cd.direction_counts(pa[pl["passes"]], pl[pl["passes"]], entered[pl["passes"]])
    assert cin["phase"] == 1 and cin["lead_sponsor_class_coarse"] == 0 and cin["any (trials)"] == 1
    out_set = ~pl["passes"]
    cout = cd.direction_counts(pa[out_set], pl[out_set], left[out_set])
    assert cout["lead_sponsor_class_coarse"] == 1 and cout["phase"] == 0 and cout["any (trials)"] == 1
    assert cd.transitions(archive, latest, entered, "phase") == "PHASE1/PHASE2 -> PHASE2 (1)"
    assert cd.transitions(archive, latest, left, "lead_sponsor_class_coarse") == "INDUSTRY -> OTHER (1)"


def test_net_summary_arithmetic():
    n = cd.net_summary(n_latest=100, drift_in=4, drift_out=6)
    assert n.loc["in the cohort on archive values", "trials"] == 102
    assert n.loc["in both", "trials"] == 96
    assert n.loc["net (latest - archive)", "trials"] == -2
    assert n.loc["entered after registration (latest only)", "share"] == pytest.approx(0.04)
    assert n.loc["left after registration (archive only)", "share"] == pytest.approx(6 / 102)
    assert n.loc["misclassified either way, share of the union", "share"] == pytest.approx(10 / 106)


def test_development_years_only():
    assert cd.development_years(load_split()) == (2019, 2019)
    no_dev = SplitConfig(version="x", status="x", key_field="study_first_submitted_date", snapshot_date=None,
                         cohort_config=None, bands=(Band("train", 2008, 2014),))
    with pytest.raises(ValueError):
        cd.development_years(no_dev)


def test_hand_written_part_is_kept(tmp_path):
    doc = tmp_path / "doc.md"
    assert cd._existing_hand_written(doc) == ""
    doc.write_text("generated\n\n" + cd.HAND_WRITTEN + "\n\n## Proposal\nkeep me\n", encoding="utf-8")
    kept = cd._existing_hand_written(doc)
    assert kept.startswith(cd.HAND_WRITTEN) and "keep me" in kept and "TABLES ABOVE" not in kept


def test_missing_values_stay_missing():
    """pd.NA from the parquet view must not become the text '<NA>'."""
    v = cd.filter_values(pd.Series(["INTERVENTIONAL", pd.NA], dtype="string"),
                         pd.Series([pd.NA, "PHASE2"], dtype="string"), pd.Series([None, "INDUSTRY"]))
    assert v.isna().to_numpy().tolist() == [[False, True, True], [True, False, False]]

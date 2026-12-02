"""Drift tests on hand-built views: changed shares, transitions, dates that move, numeric ratios.

Two views of the same four synthetic trials, with known differences: enrollment that
doubles, halves or is filled in later; a month-only start date that gets its day (a
change at day precision, not at month precision); a completion date that slips by a
year; a sponsor class that splits from OTHER to OTHER_GOV (no change on the coarse
grouping); a collaborator added later; more sites; and criteria text that changes only
in whitespace for one trial and in content for another; and a secondary outcome added
later to one trial, while another trial lists no outcomes in either view.
"""

import pandas as pd
import pytest

from trial_termination_risk.archives import drift, extract

IDS = ["NCT1", "NCT2", "NCT3", "NCT4"]


def _tables() -> dict[str, pd.DataFrame]:
    """A minimal view in the extraction layout."""
    studies = pd.DataFrame({
        "nct_id": IDS, "study_type": "INTERVENTIONAL", "phase": ["PHASE2", "PHASE3", "PHASE2", "PHASE3"],
        "enrollment": pd.array([100, 200, 50, None], dtype="Int64"), "enrollment_type": "ESTIMATED",
        "number_of_arms": pd.array([2, 2, 1, 3], dtype="Int64"),
        "start_date": pd.to_datetime(["2019-03-31", "2019-05-31", "2019-06-30", "2019-07-31"]),
        "start_date_type": "ESTIMATED",
        "primary_completion_date": pd.to_datetime(["2020-12-31"] * 4), "primary_completion_date_type": "ESTIMATED",
        "completion_date": pd.to_datetime(["2021-06-30"] * 4), "completion_date_type": "ESTIMATED",
        "has_dmc": ["t", "f", None, "t"], "is_fda_regulated_drug": "t", "is_fda_regulated_device": "f",
    })
    sponsors = pd.DataFrame({
        "nct_id": IDS, "agency_class": ["INDUSTRY", "INDUSTRY", "OTHER", "INDUSTRY"],
        "lead_or_collaborator": "lead", "name": "x",
    })
    designs = pd.DataFrame({"nct_id": IDS, "allocation": "RANDOMIZED", "intervention_model": "PARALLEL",
                            "primary_purpose": "TREATMENT", "masking": "DOUBLE"})
    interventions = pd.DataFrame({"nct_id": ["NCT1", "NCT1", "NCT2", "NCT3", "NCT4"],
                                  "intervention_type": ["DRUG", "DRUG", "BIOLOGICAL", "DRUG", "DRUG"]})
    facilities = pd.DataFrame({"nct_id": ["NCT1", "NCT1", "NCT2"]})
    countries = pd.DataFrame({"nct_id": ["NCT1", "NCT2"], "name": ["US", "US"], "removed": ["f", "f"]})
    elig = pd.DataFrame({"nct_id": IDS, "gender": "ALL", "minimum_age": "18 Years", "maximum_age": None,
                         "healthy_volunteers": "f",
                         "criteria": ["Inclusion: adults.", "Inclusion: adults.", "Inclusion: x.", None]})
    outcomes = pd.DataFrame({"nct_id": ["NCT1", "NCT1", "NCT1", "NCT2", "NCT2", "NCT3"],
                             "outcome_type": ["primary", "secondary", "other", "primary", "primary", "primary"]})
    return {"studies": studies, "sponsors": sponsors, "designs": designs, "interventions": interventions,
            "facilities": facilities, "countries": countries, "eligibilities": elig, "design_outcomes": outcomes}


@pytest.fixture
def views():
    a = _tables()
    b = _tables()
    s = b["studies"]
    s["enrollment"] = pd.array([200, 200, 25, 80], dtype="Int64")  # x2, same, x0.5, filled in
    s["enrollment_type"] = ["ACTUAL", "ESTIMATED", "ACTUAL", "ESTIMATED"]
    s["start_date"] = pd.to_datetime(["2019-03-12", "2019-05-31", "2019-06-30", "2019-07-31"])  # same month
    s["completion_date"] = pd.to_datetime(["2022-06-30", "2021-06-30", "2021-06-30", "2021-06-30"])  # +365 days
    sp = b["sponsors"]
    sp.loc[sp["nct_id"] == "NCT3", "agency_class"] = "OTHER_GOV"  # same coarse class
    b["sponsors"] = pd.concat([sp, pd.DataFrame({"nct_id": ["NCT2"], "agency_class": ["NIH"],
                                                 "lead_or_collaborator": ["collaborator"], "name": ["y"]})])
    b["facilities"] = pd.DataFrame({"nct_id": ["NCT1"] * 4 + ["NCT2"]})  # NCT1: 2 -> 4 sites
    b["design_outcomes"] = pd.concat([b["design_outcomes"], pd.DataFrame(
        {"nct_id": ["NCT1"], "outcome_type": ["secondary"]})])  # NCT1: 1 -> 2 secondary outcomes
    b["eligibilities"]["criteria"] = ["Inclusion:   adults. ", "Inclusion: adults and teens.", "Inclusion: x.", None]
    return drift.trial_fields(a, IDS), drift.trial_fields(b, IDS)


def test_trial_fields_layout(views):
    a, _ = views
    assert list(a.index) == IDS
    assert set(drift.FIELD_NAMES) <= set(a.columns)
    assert "criteria" not in a  # text is replaced by hashes and a length
    assert a.loc["NCT1", "intervention_types"] == "DRUG" and a.loc["NCT4", "collaborator_classes_coarse"] == ""
    assert a.loc["NCT1", "number_of_sites"] == 2 and a.loc["NCT4", "number_of_sites"] == 0
    assert a.loc["NCT3", "lead_sponsor_class_coarse"] == "OTHER"


def test_categorical_and_coarse_sponsor(views):
    t = drift.drift_table(*views)
    assert t.loc["lead_sponsor_class_coarse", "changed"] == 0  # OTHER -> OTHER_GOV is not a coarse change
    assert t.loc["collaborator_classes_coarse", "null_to_value"] == 1  # none -> NIH
    assert t.loc["enrollment_type", "changed"] == 2
    assert t.loc["enrollment_type", "changed_share"] == pytest.approx(0.5)
    assert "ESTIMATED -> ACTUAL (2)" in t.loc["enrollment_type", "top_changes (archive -> latest)"]
    assert t.loc["phase", "changed"] == 0 and t.loc["phase", "top_changes (archive -> latest)"] == ""


def test_numeric_ratios(views):
    t = drift.drift_table(*views)
    e = t.loc["enrollment"]
    assert e["changed"] == 3 and e["value_to_value"] == 2 and e["null_to_value"] == 1
    assert e["median_ratio_latest_to_archive"] == pytest.approx(1.25)  # median of 2.0 and 0.5
    assert e["material_share"] == pytest.approx(0.5)
    assert t.loc["number_of_sites", "median_ratio_latest_to_archive"] == pytest.approx(2.0)


def test_outcome_counts(views):
    a, b = views
    # "other" outcomes are not counted; a trial with no outcome rows counts 0.
    assert a.loc["NCT1", "primary_outcome_count"] == 1 and a.loc["NCT1", "secondary_outcome_count"] == 1
    assert a.loc["NCT2", "primary_outcome_count"] == 2 and a.loc["NCT4", "primary_outcome_count"] == 0
    t = drift.drift_table(a, b)
    assert t.loc["primary_outcome_count", "changed"] == 0
    assert t.loc["secondary_outcome_count", "changed"] == 1
    assert t.loc["secondary_outcome_count", "median_ratio_latest_to_archive"] == pytest.approx(2.0)


def test_dates_that_move(views):
    t = drift.drift_table(*views)
    s, c = t.loc["start_date"], t.loc["completion_date"]
    assert s["changed"] == 1 and s["median_shift_days"] == -19
    assert s["changed_share_month_precision"] == 0  # month-only date got its day: same month
    assert s["material_share"] == 0
    assert c["changed"] == 1 and c["median_shift_days"] == 365 and c["material_share"] == pytest.approx(0.25)
    assert c["changed_share_month_precision"] == pytest.approx(0.25)


def test_criteria_by_hash_and_length(views):
    t = drift.drift_table(*views)
    assert t.loc["criteria_text", "changed"] == 2  # whitespace edit and content edit
    assert t.loc["criteria_text_normalized", "changed"] == 1  # content edit only
    assert t.loc["criteria_text", "median_abs_length_change"] > 0


def test_content_level_ignores_markup_only():
    # Old archive markup (~ line breaks, - bullets) against current markup (* bullets, escapes).
    t = {k: v.copy() for k, v in _tables().items()}
    u = {k: v.copy() for k, v in _tables().items()}
    t["eligibilities"]["criteria"] = ["Inclusion:~- Age >= 18~- ECOG 0-1", "Inclusion:~- Adults", "x", None]
    u["eligibilities"]["criteria"] = ["Inclusion:\n\n* Age \\>= 18\n* ECOG 0-1", "Inclusion:\n\n* Adults, teens", "x", None]
    table = drift.drift_table(drift.trial_fields(t, IDS), drift.trial_fields(u, IDS))
    assert table.loc["criteria_text_normalized", "changed"] == 2  # markup counts at this level
    assert table.loc["criteria_text_content", "changed"] == 1  # only the real edit (", teens")
    assert drift.text_content("A-1 ~ *b\\") == "a1b"


def test_cohort_filter_check_counts_archive_failures(views):
    from trial_termination_risk.data.cohort import load_cohort_config

    a, b = views
    a = a.copy()
    a.loc["NCT1", "phase"] = "PHASE1/PHASE2"
    a.loc["NCT2", "study_type"] = "OBSERVATIONAL"
    a.loc["NCT2", "phase"] = "PHASE1"
    check = drift.cohort_filter_check(a, b, load_cohort_config())
    assert check.loc["phase", "fail_on_archive"] == 2
    assert check.loc["study_type", "fail_on_archive"] == 1
    assert check.loc["lead_sponsor_class_coarse", "fail_on_archive"] == 1  # NCT3 is OTHER in both views
    assert check.loc["any of the three", "fail_on_archive"] == 3


def test_stable_sets_follow_thresholds(views):
    t = drift.drift_table(*views)
    sets = drift.stable_sets(t, (0.01, 0.5))
    assert "phase" in sets[0.01] and "enrollment" not in sets[0.5]
    assert set(sets[0.01]) <= set(sets[0.5])


def test_drift_uses_drift_dev_only():
    cov = pd.DataFrame({"nct_id": ["A", "B", "C", "D"], "role": ["drift_dev", "heldout", "drift_dev", "heldout"],
                        "status": ["extracted", "extracted", "missing", "missing"]})
    assert drift.drift_dev_ids(cov) == ["A"]


def test_compare_field_counts_empty_text_as_null():
    r = drift.compare_field(pd.Series(["", "X", None]), pd.Series(["Y", "X", ""]), "category")
    assert r["changed"] == 1 and r["null_to_value"] == 1


def test_trial_fields_reads_only_kept_columns():
    # Every column trial_fields reads is one that extraction keeps, so it runs on either view.
    for name, df in _tables().items():
        assert set(df.columns) <= set(extract.TABLE_COLUMNS[name]), name

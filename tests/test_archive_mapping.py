"""Archive-to-canonical mapping tests: renames, value maps, masking, month-only dates.

The legacy spellings are the ones seen in the 2017-02-18 AACT archive; the canonical
forms are the pinned snapshot's (see docs/archive_compatibility.md).
"""

import pandas as pd
import pytest

from trial_termination_risk.archives import mapping


@pytest.mark.parametrize(
    ("table", "column", "raw", "want"),
    [
        ("studies", "phase", "Phase 2/Phase 3", "PHASE2/PHASE3"),
        ("studies", "phase", "N/A", "NA"),
        ("studies", "phase", "PHASE2", "PHASE2"),  # already canonical: unchanged
        ("studies", "study_type", "Observational [Patient Registry]", "OBSERVATIONAL"),
        ("studies", "study_type", "N/A", None),
        ("studies", "overall_status", "Active, not recruiting", "ACTIVE_NOT_RECRUITING"),
        ("studies", "overall_status", "Unknown status", "UNKNOWN"),
        ("studies", "enrollment_type", "Anticipated", "ESTIMATED"),
        ("sponsors", "agency_class", "U.S. Fed", "FED"),
        ("sponsors", "agency_class", "Industry", "INDUSTRY"),
        ("designs", "primary_purpose", "Educational/Counseling/Training", "ECT"),
        ("designs", "intervention_model", "Single Group Assignment", "SINGLE_GROUP"),
        ("interventions", "intervention_type", "Dietary Supplement", "DIETARY_SUPPLEMENT"),
        ("eligibilities", "healthy_volunteers", "Accepts Healthy Volunteers", "t"),
        ("studies", "phase", None, None),
        ("studies", "phase", "  ", None),
    ],
)
def test_map_value(table, column, raw, want):
    assert mapping.map_value(table, column, raw) == want


def test_unknown_spelling_is_unmapped():
    assert mapping.map_value("designs", "allocation", "Random Sample") is mapping.UNMAPPED
    assert mapping.map_value("studies", "phase", "Phase Two") is mapping.UNMAPPED


@pytest.mark.parametrize(
    ("raw", "flags", "want"),
    [
        ("Open Label", 0, "NONE"),
        ("No masking", 0, "NONE"),
        ("Participant, Care Provider, Investigator, Outcomes Assessor", 4, "QUADRUPLE"),
        ("Participant, Investigator", 2, "DOUBLE"),
        ("Outcomes Assessor", 1, "SINGLE"),
        ("Double Blind", 3, "TRIPLE"),  # old wording: the role flags decide
        ("Double Blind", 0, "DOUBLE"),  # no flags: the wording's own level
        ("Double-Blind", 0, "DOUBLE"),
        ("Single Blind", 0, "SINGLE"),
        ("QUADRUPLE", 4, "QUADRUPLE"),
        (None, 0, None),
    ],
)
def test_canonical_masking(raw, flags, want):
    assert mapping.canonical_masking(raw, flags) == want


def test_masking_oddities_are_unmapped():
    assert mapping.canonical_masking("Participant, Participant", 1) is mapping.UNMAPPED
    assert mapping.canonical_masking("Triple Blind", 3) is mapping.UNMAPPED


def test_studies_rename_and_month_only_dates():
    raw = pd.DataFrame({
        "nct_id": ["A", "B", "C"],
        "first_received_date": ["2017-01-10", "2017-01-20", "2016-05-01"],
        "start_date": ["2017-03-01", "2017-02-14", None],
        "start_month_year": ["March 2017", "February 14, 2017", None],
        "primary_completion_date": ["2018-02-01", "2018-05-01", "2017-06-01"],
        "primary_completion_month_year": ["February 2018", "2018-05", "June 2017"],
        "phase": ["Phase 2", "Phase 3", "Phase 2/Phase 3"],
    })
    out, unmapped = mapping.map_table("studies", raw)
    assert unmapped == {}
    assert "study_first_submitted_date" in out and "first_received_date" not in out
    assert list(out["start_date"].dt.strftime("%Y-%m-%d").fillna("-")) == ["2017-03-31", "2017-02-14", "-"]
    assert list(out["start_date_month_only"]) == [True, False, False]
    # Month-only in either format ("February 2018" or "2018-05") moves to month end.
    assert list(out["primary_completion_date"].dt.strftime("%Y-%m-%d")) == ["2018-02-28", "2018-05-31", "2017-06-30"]
    assert list(out["phase"]) == ["PHASE2", "PHASE3", "PHASE2/PHASE3"]


def test_rename_skipped_when_canonical_column_exists():
    raw = pd.DataFrame({"nct_id": ["A"], "first_received_date": ["2017-01-01"], "study_first_submitted_date": ["2017-01-02"]})
    out, _ = mapping.map_table("studies", raw)
    assert out.loc[0, "study_first_submitted_date"] == "2017-01-02"
    assert "first_received_date" in out


def test_masking_from_flags_in_designs():
    raw = pd.DataFrame({
        "nct_id": ["A", "B", "C"],
        "masking": ["Double Blind", "Double Blind", "Open Label"],
        "subject_masked": ["t", None, None],
        "caregiver_masked": ["t", None, None],
        "investigator_masked": ["t", None, None],
        "outcomes_assessor_masked": ["t", None, None],
        "allocation": ["Randomized", "Non-Randomized", None],
    })
    out, _ = mapping.map_table("designs", raw)
    assert list(out["masking"]) == ["QUADRUPLE", "DOUBLE", "NONE"]
    assert list(out["allocation"].fillna("-")) == ["RANDOMIZED", "NON_RANDOMIZED", "-"]


def test_strict_mapping_raises_and_lenient_reports():
    raw = pd.DataFrame({"nct_id": ["A", "B"], "allocation": ["Randomized", "Random Sample"]})
    with pytest.raises(mapping.UnmappedValues) as err:
        mapping.map_table("designs", raw)
    assert err.value.found == {("designs", "allocation"): ["Random Sample"]}
    out, unmapped = mapping.map_table("designs", raw, strict=False)
    assert unmapped == {("designs", "allocation"): ["Random Sample"]}
    assert out["allocation"].isna().tolist() == [False, True]


def test_countries_removed_null_means_not_removed():
    out, _ = mapping.map_table("countries", pd.DataFrame({"nct_id": ["A", "A"], "removed": [None, "t"]}))
    assert list(out["removed"]) == ["f", "t"]


def test_eligibility_age_na_is_null():
    out, _ = mapping.map_table("eligibilities", pd.DataFrame({"nct_id": ["A"], "minimum_age": ["N/A"], "maximum_age": ["65 Years"]}))
    assert pd.isna(out.loc[0, "minimum_age"]) and out.loc[0, "maximum_age"] == "65 Years"


def test_mapping_version_is_v3():
    assert mapping.MAPPING_VERSION == "archive_mapping_v3"


def test_allocation_null_becomes_na_on_single_group_designs():
    raw = pd.DataFrame({
        "nct_id": ["A", "B", "C", "D", "E"],
        "allocation": [None, None, "Non-Randomized", "Randomized", ""],
        "intervention_model": ["Single Group Assignment", "Parallel Assignment", "Single Group Assignment",
                               "SINGLE_GROUP", "SINGLE_GROUP"],
        "masking": ["Open Label"] * 5,
    })
    out, unmapped = mapping.map_table("designs", raw, strict=True)
    assert unmapped == {}
    got = out.set_index("nct_id")["allocation"]
    assert got["A"] == "NA"  # legacy single-group spelling, mapped first, then filled
    assert pd.isna(got["B"])  # not single-group: left NULL
    assert got["C"] == "NON_RANDOMIZED"  # a stated allocation is kept as written
    assert got["D"] == "RANDOMIZED"
    assert got["E"] == "NA"  # empty text is missing too


def test_dates_in_unknown_forms_are_unmapped():
    raw = pd.DataFrame({
        "nct_id": ["A", "B", "C", "D"],
        "start_date": ["2017-03-01", "03/01/2017", "2017-03-01", None],
        "start_month_year": ["March 2017", "March 2017", "Spring 2017", None],
        "study_first_submitted_date": ["2017-01-10", "2017-01-10", "2017-01-10", "2017-02-30"],
    })
    with pytest.raises(mapping.UnmappedValues) as err:
        mapping.map_table("studies", raw, strict=True)
    found = err.value.found
    assert found[("studies", "start_date")] == ["03/01/2017", "Spring 2017"]
    assert found[("studies", "study_first_submitted_date")] == ["2017-02-30"]  # ISO-shaped but not a date
    ok = raw.iloc[[0, 3]].assign(study_first_submitted_date=["2017-01-10", "2017-01-12"])
    out, _ = mapping.map_table("studies", ok, strict=True)
    assert out["start_date"].iloc[0] == pd.Timestamp("2017-03-31")
    assert mapping.unparseable_dates(pd.Series(["2017-02-14"]), pd.Series(["February 14, 2017"])) == []
    assert mapping.unparseable_dates(pd.Series(["2017-02-14"]), pd.Series(["2017-02-14"])) == []


@pytest.mark.parametrize(
    ("raw", "flags", "want"),
    [
        ("None", 0, "NONE"),
        ("Single", 1, "SINGLE"),
        ("Double", 2, "DOUBLE"),
        ("Double", 0, "DOUBLE"),  # no role flag set: the written count stands
        ("Triple", 3, "TRIPLE"),
        ("Quadruple", 4, "QUADRUPLE"),
        ("None (Open Label)", 0, "NONE"),
    ],
)
def test_title_case_masking_counts(raw, flags, want):
    assert mapping.canonical_masking(raw, flags) == want


def test_allocation_na_spelling_and_unknown_masking():
    assert mapping.map_value("designs", "allocation", "N/A") == "NA"
    assert mapping.canonical_masking("Quintuple", 0) is mapping.UNMAPPED

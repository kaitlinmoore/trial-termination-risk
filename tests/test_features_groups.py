"""Feature groups on synthetic records whose values differ between the two views."""

import pandas as pd
import pytest

from trial_termination_risk.features import groups
from trial_termination_risk.features.dictionary import load_dictionary

D = load_dictionary()
BOTH = ["NCT90000001", "NCT90000003"]
ALL = ["NCT90000001", "NCT90000002", "NCT90000003"]


def group_columns(group: str) -> list[str]:
    return [c for f in D.by_group(group) for c in f.columns]


@pytest.mark.parametrize("name", list(groups.VIEW_GROUPS))
def test_each_group_returns_exactly_its_dictionary_columns(feature_views, name):
    out = groups.VIEW_GROUPS[name](feature_views["latest"], ALL, D)
    assert list(out.columns) == group_columns(name)
    assert list(out.index) == ALL and out.index.name == "nct_id"


def test_design_differs_between_views(feature_views):
    lat = groups.design(feature_views["latest"], BOTH, D)
    arc = groups.design(feature_views["archive"], BOTH, D)
    assert lat.loc["NCT90000001", "allocation"] == "RANDOMIZED"
    assert arc.loc["NCT90000001", "allocation"] == "MISSING"
    # A phase outside the cohort rule exists only on an archive record.
    assert arc.loc["NCT90000003", "phase"] == "OTHER" and lat.loc["NCT90000003", "phase"] == "PHASE2"
    assert lat.loc["NCT90000001", ["intervention_type__drug", "intervention_type__other"]].tolist() == [True, True]
    assert arc.loc["NCT90000001", "intervention_type__other"] == False
    assert lat["number_of_arms"].dtype == "Int64"


def test_unknown_vocabulary_value_raises(feature_views):
    tables = dict(feature_views["latest"])
    tables["interventions"] = pd.DataFrame({"nct_id": ["NCT90000001"], "intervention_type": ["TELEPATHY"]})
    with pytest.raises(ValueError, match="not in the dictionary"):
        groups.design(tables, ["NCT90000001"], D)


def test_eligibility_ages_and_no_limit(feature_views):
    out = groups.eligibility(feature_views["latest"], ALL, D)
    one, two = out.loc["NCT90000001"], out.loc["NCT90000002"]
    assert one["min_age_years"] == 18 and not one["min_age_none"]
    # No upper limit is an indicator with a null value, never zero.
    assert pd.isna(one["max_age_years"]) and one["max_age_none"]
    assert two["min_age_years"] == pytest.approx(0.5) and two["max_age_years"] == 17
    assert out.loc["NCT90000001", "healthy_volunteers"] == "NO"
    assert out.loc["NCT90000002", "healthy_volunteers"] == "YES"


@pytest.mark.parametrize(("text", "years", "none"), [
    ("18 Years", 18.0, False), ("1 Year", 1.0, False), ("6 Months", 0.5, False), ("N/A", None, True),
    (None, None, True), ("", None, True), (pd.NA, None, True), ("26 Weeks", 26 * 7 / 365.25, False),
])
def test_parse_age(text, years, none):
    y, n = groups.parse_age(text)
    assert n == none
    assert (y is None and years is None) or y == pytest.approx(years)


def test_parse_age_rejects_unknown_spelling():
    with pytest.raises(ValueError):
        groups.parse_age("eighteen")


def test_criteria_counts_equal_across_formats(feature_views):
    lat = groups.eligibility(feature_views["latest"], BOTH, D)
    arc = groups.eligibility(feature_views["archive"], BOTH, D)
    cols = ["criteria_inclusion_count", "criteria_exclusion_count", "criteria_unsectioned_count",
            "criteria_content_length"]
    assert lat.loc["NCT90000001", cols].tolist() == arc.loc["NCT90000001", cols].tolist()
    assert lat.loc["NCT90000001", ["criteria_inclusion_count", "criteria_exclusion_count"]].tolist() == [2, 3]
    # No criteria text: every count is null, not zero.
    assert arc.loc["NCT90000003", cols].isna().all()


def test_scale_counts_sites_and_countries_in_each_view(feature_views):
    lat = groups.scale(feature_views["latest"], ALL, D)
    arc = groups.scale(feature_views["archive"], BOTH, D)
    assert lat.loc["NCT90000001", "number_of_sites"] == 5 and arc.loc["NCT90000001", "number_of_sites"] == 2
    # Canada is marked removed in the latest view only.
    assert lat.loc["NCT90000001", "number_of_countries"] == 2 and arc.loc["NCT90000001", "number_of_countries"] == 2
    assert lat.loc["NCT90000003", "number_of_sites"] == 0  # no facility rows: none listed
    assert arc.loc["NCT90000001", "enrollment"] == 100 and lat.loc["NCT90000001", "enrollment"] == 87
    assert arc.loc["NCT90000001", "enrollment_type"] == "ESTIMATED"


def test_timing_uses_each_views_dates_and_month_only_rule(feature_views):
    lat = groups.timing(feature_views["latest"], ALL, D)
    arc = groups.timing(feature_views["archive"], BOTH, D)
    # Archive: 2019-03-31 (month-only, last day) to 2020-06-30 (month-only).
    assert arc.loc["NCT90000001", "planned_duration_days"] == 457
    assert arc.loc["NCT90000001", "planned_duration_month_only"]
    # Latest: 2019-04-15 to 2021-01-10, day precision.
    assert lat.loc["NCT90000001", "planned_duration_days"] == 636
    assert not lat.loc["NCT90000001", "planned_duration_month_only"]
    assert lat.loc["NCT90000002", "planned_duration_month_only"]


def test_outcome_counts_in_both_views(feature_views):
    lat = groups.outcomes(feature_views["latest"], ALL, D)
    arc = groups.outcomes(feature_views["archive"], BOTH, D)
    # "other" outcomes are not counted; secondary outcomes added after the archive copy show up.
    assert lat.loc["NCT90000001", ["primary_outcome_count", "secondary_outcome_count"]].tolist() == [1, 3]
    assert arc.loc["NCT90000001", ["primary_outcome_count", "secondary_outcome_count"]].tolist() == [1, 1]
    # Outcomes listed but none secondary: a real 0, not missing.
    assert lat.loc["NCT90000003", "secondary_outcome_count"] == 0 and not lat.loc["NCT90000003", "outcomes_none_listed"]
    assert arc.loc["NCT90000003", ["primary_outcome_count", "secondary_outcome_count"]].tolist() == [2, 1]
    # No outcome rows at all: both counts null, flagged by the indicator.
    assert lat.loc["NCT90000002", ["primary_outcome_count", "secondary_outcome_count"]].isna().all()
    assert lat.loc["NCT90000002", "outcomes_none_listed"]
    assert lat["primary_outcome_count"].dtype == "Int64" and lat["outcomes_none_listed"].dtype == bool


def test_outcome_counts_read_only_the_outcome_type(feature_views):
    # Extraction keeps nct_id and outcome_type only; the group must not need anything else.
    from trial_termination_risk.archives.extract import TABLE_COLUMNS

    assert TABLE_COLUMNS["design_outcomes"] == ("nct_id", "outcome_type")
    tables = dict(feature_views["latest"])
    tables["design_outcomes"] = tables["design_outcomes"][["nct_id", "outcome_type"]]
    assert groups.outcomes(tables, ALL, D).loc["NCT90000001", "secondary_outcome_count"] == 3


def test_oversight_missing_is_its_own_level(feature_views):
    lat = groups.oversight(feature_views["latest"], BOTH, D)
    arc = groups.oversight(feature_views["archive"], BOTH, D)
    assert lat.loc["NCT90000001"].tolist() == ["YES", "NO", "NO"]
    assert arc.loc["NCT90000001"].tolist() == ["MISSING", "MISSING", "MISSING"]


def test_sponsors_coarse_collaborator_classes(feature_views):
    lat = groups.sponsors(feature_views["latest"], ALL, D)
    arc = groups.sponsors(feature_views["archive"], BOTH, D)
    assert lat.loc["NCT90000001", "collaborator_count"] == 2
    # NIH stays NIH; OTHER_GOV folds into OTHER on the coarse grouping.
    assert lat.loc["NCT90000001", ["collaborator_class__nih", "collaborator_class__other",
                                   "collaborator_class__industry"]].tolist() == [True, True, False]
    assert arc.loc["NCT90000001", "collaborator_count"] == 0
    assert not arc.loc["NCT90000001", [c for c in arc if c.startswith("collaborator_class__")]].any()


def test_therapeutic_area_reads_only_the_browse_terms_it_is_given(feature_views):
    browse = feature_views["latest"]["browse_conditions"]
    out = groups.therapeutic_area(browse, ALL, D)
    assert list(out.columns) == group_columns("therapeutic_area")
    assert out.loc["NCT90000001", ["ta__neoplasms", "ta__respiratory", "ta__other"]].tolist() == [True, True, False]
    assert out.loc["NCT90000003", "ta__other"]  # a pooled heading
    assert out.loc["NCT90000002", "ta_no_mesh"] and not out.loc["NCT90000002", "ta__other"]
    # The archive's own browse terms would give a different answer; the builder never passes them.
    arc_terms = groups.therapeutic_area(feature_views["archive"]["browse_conditions"], ["NCT90000001"], D)
    assert arc_terms.loc["NCT90000001", "ta__other"] and not arc_terms.loc["NCT90000001", "ta__neoplasms"]

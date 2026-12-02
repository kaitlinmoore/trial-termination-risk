"""The feature dictionary: well formed, consistent with the stable set, and its doc is current."""

import dataclasses

import pytest

from trial_termination_risk.archives import drift
from trial_termination_risk.features import dictionary as fd
from trial_termination_risk.paths import DOCS_DIR


@pytest.fixture
def d():
    return fd.load_dictionary()


def test_dictionary_is_well_formed(d):
    assert fd.check_dictionary(d) == []
    assert d.version == "features_v1"
    assert set(d.feature_columns("honest")) <= set(d.feature_columns("honest_plus_collaborators"))
    assert set(d.feature_columns("honest_plus_collaborators")) <= set(d.feature_columns("full")) == set(d.columns)


def test_set_membership_follows_the_stable_set_config(d):
    stable, additions = fd.load_stable_set()
    assert fd.membership_problems(d, stable, additions) == []
    # Every stable field the cohort doesn't hold constant has a feature.
    constant_in_cohort = {"study_type", "lead_sponsor_class_coarse"}
    assert stable - constant_in_cohort <= {f.stable_field for f in d.features}


def test_stable_fields_name_drift_fields(d):
    linked = {f.stable_field for f in d.features if f.stable_field}
    assert linked <= set(drift.FIELD_NAMES)


def test_membership_check_catches_a_misplaced_feature(d):
    stable, additions = fd.load_stable_set()
    f = d.feature("number_of_arms")
    moved = dataclasses.replace(d, features=tuple(
        dataclasses.replace(x, sets=("full", "honest")) if x is f else x for x in d.features))
    assert any("number_of_arms" in p for p in fd.membership_problems(moved, stable, additions))


def test_check_catches_a_category_without_missing_level(d):
    f = d.feature("gender")
    broken = dataclasses.replace(d, features=tuple(
        dataclasses.replace(x, values=("ALL", "FEMALE", "MALE")) if x is f else x for x in d.features))
    assert any("MISSING" in p for p in fd.check_dictionary(broken))


def test_multi_hot_columns(d):
    assert d.feature("intervention_type").columns[0] == "intervention_type__drug"
    assert fd.multi_hot_column("intervention_type", "DIETARY_SUPPLEMENT") == "intervention_type__dietary_supplement"
    assert d.feature_columns("honest_plus_collaborators")[-4:] == [
        "collaborator_class__industry", "collaborator_class__nih", "collaborator_class__fed",
        "collaborator_class__other"]


def test_therapeutic_area_values_match_categories(d):
    ta = d.raw["therapeutic_area"]
    assert list(d.feature("ta").values) == [*ta["categories"], "other"]


def test_generated_doc_is_current(d):
    assert (DOCS_DIR / "features.md").read_text(encoding="utf-8") == fd.render(d)


def test_unknown_feature_set_raises(d):
    with pytest.raises(KeyError):
        d.feature_columns("everything")

"""The feature dictionary: well formed, its feature sets follow the approved rules, and its doc is current."""

import dataclasses

import pytest

from trial_termination_risk.archives import drift
from trial_termination_risk.features import dictionary as fd
from trial_termination_risk.paths import DOCS_DIR

FDA_FLAGS = {"is_fda_regulated_drug", "is_fda_regulated_device"}


@pytest.fixture
def d():
    return fd.load_dictionary()


def names(d, set_name: str) -> set[str]:
    return {f.name for f in d.features if set_name in f.sets}


def test_dictionary_is_well_formed(d):
    assert fd.check_dictionary(d) == []
    assert d.version == "features_v2"
    assert d.set_names == ("full", "honest", "honest_plus_collaborators", "honest_plus_ta")
    for variant in ("honest_plus_collaborators", "honest_plus_ta"):
        assert set(d.feature_columns("honest")) <= set(d.feature_columns(variant)) <= set(d.feature_columns("full"))


def test_set_membership_follows_the_rules(d):
    stable, additions = fd.load_stable_set()
    assert fd.membership_problems(d, stable, additions) == []
    # Every stable field the cohort doesn't hold constant has a feature.
    constant_in_cohort = {"study_type", "lead_sponsor_class_coarse"}
    assert stable - constant_in_cohort <= {f.stable_field for f in d.features}


def test_sets_match_the_approved_definitions(d):
    """The approved sets, written out independently of `feature_set_rules`."""
    stable, _ = fd.load_stable_set()
    every = {f.name for f in d.features}
    history = {f.name for f in d.by_group("sponsor_history")}
    ta = {f.name for f in d.by_group("therapeutic_area")}
    honest = {f.name for f in d.features if f.stable_field in stable} - FDA_FLAGS | history
    # full: every model feature except the two FDA-regulated flags.
    assert names(d, "full") == every - FDA_FLAGS
    # honest: the stable fields' features except the FDA flags, plus the three sponsor-history columns.
    assert names(d, "honest") == honest
    assert history == {"sponsor_prior_registered", "sponsor_prior_resolved", "sponsor_prior_termination_rate"}
    # Variants: honest plus collaborator classes; honest plus the therapeutic-area columns.
    assert names(d, "honest_plus_collaborators") == honest | {"collaborator_class"}
    assert names(d, "honest_plus_ta") == honest | ta
    assert ta == {"ta", "ta_no_mesh"}
    # Outcome counts are full only until the stable set says otherwise.
    for f in d.by_group("outcomes"):
        assert f.sets == ("full",)


def test_fda_flags_are_in_the_tables_but_in_no_set(d):
    assert FDA_FLAGS <= {f.name for f in d.features}
    assert {f.name for f in d.unused_features()} == FDA_FLAGS
    for set_name in d.set_names:
        assert not FDA_FLAGS & set(d.feature_columns(set_name))
    assert FDA_FLAGS <= set(d.columns)


def test_stable_fields_name_drift_fields(d):
    linked = {f.stable_field for f in d.features if f.stable_field}
    assert linked <= set(drift.FIELD_NAMES)


def _with_sets(d, name, sets):
    return dataclasses.replace(d, features=tuple(
        dataclasses.replace(x, sets=sets) if x.name == name else x for x in d.features))


@pytest.mark.parametrize(("name", "sets"), [
    ("number_of_arms", ("full", "honest", "honest_plus_collaborators", "honest_plus_ta")),  # not stable
    ("is_fda_regulated_drug", ("full",)),  # excluded from every set
    ("sponsor_prior_resolved", ("full",)),  # sponsor history belongs in honest
    ("ta", ("full", "honest", "honest_plus_collaborators", "honest_plus_ta")),  # TA is a variant only
    ("primary_outcome_count", ("full", "honest", "honest_plus_collaborators", "honest_plus_ta")),
])
def test_membership_check_catches_a_misplaced_feature(d, name, sets):
    stable, additions = fd.load_stable_set()
    assert any(name in p for p in fd.membership_problems(_with_sets(d, name, sets), stable, additions))


def test_a_feature_in_a_set_must_be_in_full(d):
    assert any("must be in full" in p for p in fd.check_dictionary(_with_sets(d, "phase", ("honest",))))


def test_check_catches_a_category_without_missing_level(d):
    f = d.feature("gender")
    broken = dataclasses.replace(d, features=tuple(
        dataclasses.replace(x, values=("ALL", "FEMALE", "MALE")) if x is f else x for x in d.features))
    assert any("MISSING" in p for p in fd.check_dictionary(broken))


def test_outcome_counts_share_one_indicator(d):
    for name in ("primary_outcome_count", "secondary_outcome_count"):
        f = d.feature(name)
        assert (f.group, f.source, f.missing, f.indicator) == ("outcomes", "view", "indicator", "outcomes_none_listed")
    assert d.feature("outcomes_none_listed").type == "boolean"


def test_multi_hot_columns(d):
    assert d.feature("intervention_type").columns[0] == "intervention_type__drug"
    assert fd.multi_hot_column("intervention_type", "DIETARY_SUPPLEMENT") == "intervention_type__dietary_supplement"
    extra = set(d.feature_columns("honest_plus_collaborators")) - set(d.feature_columns("honest"))
    assert extra == {"collaborator_class__industry", "collaborator_class__nih", "collaborator_class__fed",
                     "collaborator_class__other"}


def test_therapeutic_area_values_match_categories(d):
    ta = d.raw["therapeutic_area"]
    assert list(d.feature("ta").values) == [*ta["categories"], "other"]


def test_approved_settings_are_marked(d):
    assert d.raw["therapeutic_area"]["status"].startswith("approved")
    sh = d.raw["sponsor_history"]
    assert sh["status"].startswith("approved")
    assert sh["resolution_buffer_days"] == 90 and sh["smoothing"]["pseudo_trials"] == 10


def test_v1_dictionary_still_loads_and_meets_its_own_rules():
    v1 = fd.load_dictionary(fd.V1_PATH)
    stable, additions = fd.load_stable_set()
    assert v1.version == "features_v1" and v1.set_names == ("full", "honest", "honest_plus_collaborators")
    assert fd.membership_problems(v1, stable, additions) == []
    assert len(v1.columns) == 64


def test_generated_doc_is_current(d):
    assert (DOCS_DIR / "features.md").read_text(encoding="utf-8") == fd.render(d)


def test_unknown_feature_set_raises(d):
    with pytest.raises(KeyError):
        d.feature_columns("everything")
    with pytest.raises(KeyError):
        fd.load_dictionary(fd.V1_PATH).feature_columns("honest_plus_ta")

"""Cohort rule tests on synthetic rows: phase spellings, sponsor class, date bounds, labels."""

from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.data.cohort import (
    canonical,
    canonical_phase,
    canonical_status,
    filter_cohort,
    load_cohort_config,
    parse_label_rule,
)

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def candidates() -> pd.DataFrame:
    # keep_default_na=False would keep "" as a string; the filter must cope with NaN.
    return pd.read_csv(FIXTURES / "cohort_candidates.csv", dtype=str)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Phase 2", "PHASE2"),
        ("PHASE2", "PHASE2"),
        ("Phase 2/Phase 3", "PHASE2/PHASE3"),
        ("PHASE2/PHASE3", "PHASE2/PHASE3"),
        ("PHASE2|PHASE3", "PHASE2/PHASE3"),
        ("PHASE2, PHASE3", "PHASE2/PHASE3"),
        (" phase 3 ", "PHASE3"),
        ("EARLY_PHASE1", "EARLYPHASE1"),
        ("Early Phase 1", "EARLYPHASE1"),
        (None, None),
        ("", None),
        (float("nan"), None),
        (pd.NA, None),
    ],
)
def test_canonical_phase(raw, expected):
    assert canonical_phase(raw) == expected


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA, pd.NaT])
def test_canonical_forms_keep_missing_values_missing(missing):
    # pd.NA comes from nullable parquet columns; it must not become the text "<NA>".
    assert canonical(missing) is None
    assert canonical_status(missing) is None
    assert canonical_phase(missing) is None


def test_canonical_on_a_nullable_string_series():
    # Before the fix, the missing value became the text "<NA>" and looked like a category.
    s = pd.Series(["industry", pd.NA, " Other "], dtype="string")
    out = s.astype(object).map(canonical)
    assert out[0] == "INDUSTRY" and out[2] == "OTHER"
    assert pd.isna(out[1]) and "<NA>" not in set(out.dropna())


def test_filter_matches_expected_rows(candidates):
    config = load_cohort_config(FIXTURES / "cohort_bounded.yaml")
    kept = filter_cohort(candidates, config)
    expected = set(candidates.loc[candidates["expect_in_cohort"] == "1", "nct_id"])
    assert set(kept["nct_id"]) == expected


def test_project_config_loads_approved_and_bounded():
    config = load_cohort_config()
    assert config.version == "cohort_v1"
    assert config.status == "approved"
    assert config.registration_date_field == "study_first_submitted_date"
    assert config.phases == {"PHASE2", "PHASE2/PHASE3", "PHASE3"}
    assert config.lead_sponsor_classes == {"INDUSTRY"}
    assert str(config.registered_before) == "2019-01-01"


def test_project_upper_bound_drops_2019_and_later(candidates):
    kept = set(filter_cohort(candidates, load_cohort_config())["nct_id"])
    assert "NCT90000012" not in kept  # 2020 registration
    assert "NCT90000004" not in kept


def test_project_label_rule():
    rule = load_cohort_config().labels
    assert rule.positive == {"TERMINATED"} and rule.negative == {"COMPLETED"}
    assert rule.excluded == {
        "WITHDRAWN": "withdrawn",
        "SUSPENDED": "suspended",
        "UNKNOWN": "unknown",
        "NOT_YET_RECRUITING": "open",
        "RECRUITING": "open",
        "ENROLLING_BY_INVITATION": "open",
        "ACTIVE_NOT_RECRUITING": "open",
    }
    assert rule.sensitivity_as_terminated == {"UNKNOWN"}


@pytest.mark.parametrize(
    ("raw_status", "label", "sensitivity", "reason"),
    [
        ("Terminated", 1, 1, None),
        ("COMPLETED", 0, 0, None),
        ("Withdrawn", None, None, "withdrawn"),
        ("SUSPENDED", None, None, "suspended"),
        ("Unknown status", None, 1, "unknown"),  # sensitivity counts unknown as terminated
        ("Active, not recruiting", None, None, "open"),
        ("RECRUITING", None, None, "open"),
    ],
)
def test_label_rule_per_status(raw_status, label, sensitivity, reason):
    rule = load_cohort_config().labels
    status = canonical_status(raw_status)
    assert rule.label(status) == label
    assert rule.sensitivity_label(status) == sensitivity
    assert rule.exclusion_reason(status) == reason


@pytest.mark.parametrize("status", ["AVAILABLE", "WITHHELD", None])
def test_status_outside_rule_raises(status):
    # A new AACT status must stop the build, not quietly get a label or no label.
    rule = load_cohort_config().labels
    with pytest.raises(KeyError):
        rule.label(status)
    with pytest.raises(KeyError):
        rule.exclusion_reason(status)


def test_label_rule_rejects_status_in_two_groups():
    with pytest.raises(ValueError, match="more than one"):
        parse_label_rule({"positive": ["TERMINATED"], "negative": ["TERMINATED"], "excluded": {}})


def test_label_rule_rejects_sensitivity_on_labeled_status():
    raw = {"positive": ["TERMINATED"], "negative": ["COMPLETED"], "excluded": {"UNKNOWN": "unknown"},
           "sensitivity_as_terminated": ["COMPLETED"]}
    with pytest.raises(ValueError, match="excluded statuses only"):
        parse_label_rule(raw)

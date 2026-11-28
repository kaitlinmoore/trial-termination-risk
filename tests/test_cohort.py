"""Cohort filter tests on synthetic rows: phase spellings, sponsor class, date bounds."""

from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.data.cohort import (
    canonical_phase,
    filter_cohort,
    load_cohort_config,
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
    ],
)
def test_canonical_phase(raw, expected):
    assert canonical_phase(raw) == expected


def test_filter_matches_expected_rows(candidates):
    config = load_cohort_config(FIXTURES / "cohort_bounded.yaml")
    kept = filter_cohort(candidates, config)
    expected = set(candidates.loc[candidates["expect_in_cohort"] == "1", "nct_id"])
    assert set(kept["nct_id"]) == expected


def test_project_config_loads_and_has_open_upper_bound():
    config = load_cohort_config()
    assert config.version == "cohort_v1"
    assert config.registration_date_field == "study_first_submitted_date"
    assert config.phases == {"PHASE2", "PHASE2/PHASE3", "PHASE3"}
    assert config.lead_sponsor_classes == {"INDUSTRY"}


def test_open_upper_bound_keeps_late_registrations(candidates):
    config = load_cohort_config()  # registered_before is null in cohort_v1
    kept = filter_cohort(candidates, config)
    assert "NCT90000012" in set(kept["nct_id"])  # 2020 registration, excluded only when bounded
    assert "NCT90000004" not in set(kept["nct_id"])

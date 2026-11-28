"""Cohort-table build tests on synthetic candidate rows (no AACT snapshot needed).

Checks the window (2008 through the development year 2019), role and label assignment,
that the output meets the schema contract, and that the build refuses to guess: a status
outside the label rule, or configs that disagree, stop it.
"""

import dataclasses
from datetime import date

import pandas as pd
import pytest

from trial_termination_risk.data import schema
from trial_termination_risk.data.cohort import load_cohort_config
from trial_termination_risk.data.cohort_table import build_cohort_table, check_configs
from trial_termination_risk.data.split import load_split

SNAPSHOT = "2026-11-01"


def candidate(nct_id, submitted, status, phase="PHASE2", sponsor_class="INDUSTRY", study_type="INTERVENTIONAL"):
    # Same columns as aact.cohort_candidates returns, with AACT-style spellings.
    reg = pd.Timestamp(submitted)
    return {
        "nct_id": nct_id,
        "study_type": study_type,
        "phase": phase,
        "overall_status": status,
        "study_first_submitted_date": reg,
        "study_first_posted_date": reg + pd.Timedelta(days=5),
        "lead_sponsor_class": sponsor_class,
        "lead_sponsor_name": "Example Pharma",
    }


@pytest.fixture
def candidates():
    return pd.DataFrame(
        [
            candidate("NCT90200001", "2007-12-31", "COMPLETED"),  # before the window
            candidate("NCT90200002", "2008-01-01", "Completed", phase="Phase 2/Phase 3"),
            candidate("NCT90200003", "2015-05-05", "TERMINATED"),
            candidate("NCT90200004", "2017-02-02", "Unknown status"),
            candidate("NCT90200005", "2018-12-31", "WITHDRAWN"),
            candidate("NCT90200006", "2019-01-01", "TERMINATED"),  # drift_dev, labeled
            candidate("NCT90200007", "2019-12-31", "Active, not recruiting"),
            candidate("NCT90200008", "2020-01-01", "COMPLETED"),  # after every role
            candidate("NCT90200009", "2012-01-01", "COMPLETED", phase="PHASE1"),  # filtered out
            candidate("NCT90200010", "2012-01-01", "COMPLETED", sponsor_class="OTHER"),  # filtered out
        ]
    )


@pytest.fixture
def table(candidates):
    return build_cohort_table(candidates, load_cohort_config(), load_split(), SNAPSHOT)


def test_window_runs_2008_through_development_year(table):
    assert table["nct_id"].tolist() == [f"NCT9020000{i}" for i in range(2, 8)]


def test_roles_labels_and_eligibility(table):
    got = table.set_index("nct_id")[["role", "overall_status", "label", "exclusion_reason", "rq1_eligible"]]
    expected = {
        "NCT90200002": ("train", "COMPLETED", 0, None, True),
        "NCT90200003": ("validation", "TERMINATED", 1, None, True),
        "NCT90200004": ("heldout", "UNKNOWN", None, "unknown", False),
        "NCT90200005": ("heldout", "WITHDRAWN", None, "withdrawn", False),
        "NCT90200006": ("drift_dev", "TERMINATED", 1, None, False),  # labeled, never modeled
        "NCT90200007": ("drift_dev", "ACTIVE_NOT_RECRUITING", None, "open", False),
    }
    for nct_id, values in expected.items():
        actual = tuple(None if pd.isna(v) else v for v in got.loc[nct_id])
        assert actual == values, nct_id
    assert table.set_index("nct_id").loc["NCT90200004", "label_unknown_as_terminated"] == 1
    assert table.set_index("nct_id").loc["NCT90200002", "phase"] == "PHASE2/PHASE3"


def test_built_table_meets_contract(table):
    assert schema.validate(table) == []
    assert set(table.columns) == set(schema.COLUMN_NAMES)


def test_status_outside_rule_stops_the_build(candidates):
    candidates.loc[candidates["nct_id"] == "NCT90200003", "overall_status"] = "AVAILABLE"
    with pytest.raises(ValueError, match="AVAILABLE"):
        build_cohort_table(candidates, load_cohort_config(), load_split(), SNAPSHOT)


def test_configs_must_agree():
    cohort, split = load_cohort_config(), load_split()
    assert check_configs(cohort, split, SNAPSHOT) == []
    moved = dataclasses.replace(cohort, registered_before=date(2020, 1, 1))
    assert any("last modeling band" in p for p in check_configs(moved, split, SNAPSHOT))
    assert any("snapshot" in p for p in check_configs(cohort, split, "2026-12-01"))
    with pytest.raises(ValueError, match="config mismatch"):
        build_cohort_table(pd.DataFrame(), moved, split, SNAPSHOT)

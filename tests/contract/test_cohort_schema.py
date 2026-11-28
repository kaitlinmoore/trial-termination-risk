"""Contract tests for the cohort-table schema.

One valid fixture (tests/fixtures/cohort_table_valid.csv, synthetic trials covering every
role and every kind of status) must pass `validate`. Each other case breaks exactly one
rule of the contract by editing a copy of that fixture, and must be caught with the
matching message. The last test checks the real table when it has been built, and is
skipped otherwise (a fresh clone has no data).
"""

from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.data import schema
from trial_termination_risk.data.cohort_table import cohort_table_path

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.fixture
def valid() -> pd.DataFrame:
    return schema.coerce(pd.read_csv(FIXTURES / "cohort_table_valid.csv", dtype=str))


def row(df: pd.DataFrame, nct_id: str) -> pd.Index:
    return df.index[df["nct_id"] == nct_id]


def test_valid_fixture_passes(valid):
    assert schema.validate(valid) == []
    assert schema.report(valid) == {"posted_before_submitted": 0}


def test_fixture_covers_every_role_and_reason(valid):
    # If the fixture stops covering a case, the failing cases below lose their meaning.
    assert set(valid["role"]) == {"train", "validation", "heldout", "drift_dev"}
    assert set(valid["exclusion_reason"].dropna()) == {"withdrawn", "suspended", "unknown", "open"}
    assert valid.loc[valid["role"] == "drift_dev", "label"].notna().any()


# Each invariant breaker edits the valid fixture in place to violate one invariant.
def dup_id(df):
    df.loc[row(df, "NCT90100002"), "nct_id"] = "NCT90100001"


def label_off_status(df):
    df.loc[row(df, "NCT90100001"), "label"] = 1  # completed trial labeled terminated


def sensitivity_off_status(df):
    df.loc[row(df, "NCT90100004"), "label_unknown_as_terminated"] = pd.NA  # unknown must be 1


def exclusion_reason_off_status(df):
    df.loc[row(df, "NCT90100003"), "exclusion_reason"] = "open"  # withdrawn trial


def labeled_trial_with_reason(df):
    df.loc[row(df, "NCT90100002"), "exclusion_reason"] = "withdrawn"


def role_off_split(df):
    df.loc[row(df, "NCT90100005"), "role"] = "heldout"  # registered 2016: validation


def drift_dev_as_band(df):
    # Registered 2019, so drift_dev. The unlabeled 2019 trial keeps rq1_eligible correct
    # either way, so only the role check fires.
    df.loc[row(df, "NCT90100010"), "role"] = "heldout"


def year_off_date(df):
    df.loc[row(df, "NCT90100002"), "registration_year"] = 2013


def eligible_outside_bands(df):
    df.loc[row(df, "NCT90100009"), "rq1_eligible"] = True  # labeled, but drift_dev


def ineligible_labeled_band_trial(df):
    df.loc[row(df, "NCT90100007"), "rq1_eligible"] = False


def eligible_without_label(df):
    df.loc[row(df, "NCT90100004"), "rq1_eligible"] = True


def snapshot_not_constant(df):
    df.loc[row(df, "NCT90100001"), "snapshot_date"] = pd.Timestamp("2026-10-01")


def cohort_version_not_constant(df):
    df.loc[row(df, "NCT90100001"), "cohort_version"] = "cohort_v2"


def split_version_not_constant(df):
    df.loc[row(df, "NCT90100001"), "split_version"] = "split_v2"


INVARIANT_CASES = [
    (dup_id, "nct_id not unique"),
    (label_off_status, "label disagrees with overall_status"),
    (sensitivity_off_status, "label_unknown_as_terminated disagrees"),
    (exclusion_reason_off_status, "exclusion_reason disagrees"),
    (labeled_trial_with_reason, "exclusion_reason disagrees"),
    (role_off_split, "role disagrees with the split"),
    (drift_dev_as_band, "role disagrees with the split"),
    (year_off_date, "registration_year differs"),
    (eligible_outside_bands, "rq1_eligible disagrees"),
    (ineligible_labeled_band_trial, "rq1_eligible disagrees"),
    (eligible_without_label, "rq1_eligible disagrees"),
    (snapshot_not_constant, "snapshot_date is not constant"),
    (cohort_version_not_constant, "cohort_version is not constant"),
    (split_version_not_constant, "split_version is not constant"),
]


@pytest.mark.parametrize(("breaker", "message"), INVARIANT_CASES, ids=[c[0].__name__ for c in INVARIANT_CASES])
def test_invariant_violation_is_caught(valid, breaker, message):
    breaker(valid)
    problems = schema.validate(valid)
    assert len(problems) == 1, problems  # one broken rule, one message
    assert message in problems[0]


# Structure breakers return the broken frame (some change columns, not just values).
def missing_column(df):
    return df.drop(columns="role")


def extra_column(df):
    return df.assign(why_stopped="free text must never enter this table")


def wrong_dtype(df):
    return df.assign(registration_year=df["registration_year"].astype("string"))


def null_in_required(df):
    df.loc[row(df, "NCT90100001"), "study_first_posted_date"] = pd.NaT
    return df


def status_outside_rule(df):
    df.loc[row(df, "NCT90100001"), "overall_status"] = "AVAILABLE"
    return df


def label_outside_zero_one(df):
    df.loc[row(df, "NCT90100001"), "label"] = 2
    return df


def unknown_role(df):
    df.loc[row(df, "NCT90100001"), "role"] = "test"
    return df


STRUCTURE_CASES = [
    (missing_column, "missing columns"),
    (extra_column, "unexpected columns"),
    (wrong_dtype, "registration_year: dtype"),
    (null_in_required, "study_first_posted_date: 1 null"),
    (status_outside_rule, "overall_status: values not allowed"),
    (label_outside_zero_one, "label: values outside"),
    (unknown_role, "role: values not allowed"),
]


@pytest.mark.parametrize(("breaker", "message"), STRUCTURE_CASES, ids=[c[0].__name__ for c in STRUCTURE_CASES])
def test_structure_violation_is_caught(valid, breaker, message):
    problems = schema.validate(breaker(valid))
    assert any(message in p for p in problems), problems


def test_posted_before_submitted_is_reported_not_failed(valid):
    valid.loc[row(valid, "NCT90100002"), "study_first_posted_date"] = pd.Timestamp("2012-06-01")
    assert schema.validate(valid) == []
    assert schema.report(valid) == {"posted_before_submitted": 1}


def test_contract_survives_parquet_round_trip(valid, tmp_path):
    path = tmp_path / "t.parquet"
    valid.to_parquet(path, index=False)
    assert schema.validate(pd.read_parquet(path)) == []


def test_built_table_meets_contract():
    path = cohort_table_path("2026-11-01")
    if not path.exists():
        pytest.skip(f"cohort table not built ({path}); needs the AACT snapshot")
    assert schema.validate(pd.read_parquet(path)) == []

"""Contract tests for the feature tables (features/schema.py).

Valid tables are built from the synthetic two-view fixture with the real builder
(`build.view_features`) and must pass `validate` and `validate_pair`. Each other case
breaks one rule on a copy and must be caught. The last test checks the real tables when
they have been built, and is skipped otherwise (a fresh clone has no data).
"""

import pandas as pd
import pytest

from trial_termination_risk.features import schema
from trial_termination_risk.features.build import (
    archive_path,
    latest_path,
    view_features,
)
from trial_termination_risk.features.dictionary import load_dictionary

D = load_dictionary()
SNAPSHOT = "2026-11-01"


@pytest.fixture
def history():
    # Point-in-time values are computed once per trial and copied into both tables.
    idx = pd.Index(["NCT90000001", "NCT90000002", "NCT90000003"], name="nct_id")
    return pd.DataFrame({"sponsor_prior_registered": pd.array([12, 0, 13], dtype="Int64"),
                         "sponsor_prior_resolved": pd.array([7, 0, 7], dtype="Int64"),
                         "sponsor_prior_termination_rate": pd.array([0.2, 0.13, 0.2], dtype="Float64")}, index=idx)


@pytest.fixture
def tables(feature_views, history):
    browse = feature_views["latest"]["browse_conditions"]
    latest = view_features(feature_views["latest"], ["NCT90000001", "NCT90000002", "NCT90000003"], browse,
                           history, D, "latest", SNAPSHOT)
    archive = view_features(feature_views["archive"], ["NCT90000001", "NCT90000003"], browse, history, D,
                            "archive", SNAPSHOT, "archive_view_v2", "archive_match_v3")
    return latest, archive


def test_valid_tables_pass(tables):
    latest, archive = tables
    assert schema.validate(latest, D, "latest") == []
    assert schema.validate(archive, D, "archive") == []
    assert schema.validate_pair(latest, archive, D) == []


def test_identical_columns_in_both_tables(tables):
    latest, archive = tables
    assert list(latest.columns) == list(archive.columns) == schema.expected_columns(D)
    assert list(latest.dtypes) == list(archive.dtypes)


def test_view_columns_do_differ(tables):
    # The fixture's records differ between views; the contract must not hide that.
    latest, archive = (t.set_index("nct_id") for t in tables)
    assert latest.loc["NCT90000001", "enrollment"] != archive.loc["NCT90000001", "enrollment"]


def test_parquet_round_trip_keeps_the_contract(tables, tmp_path):
    latest, _ = tables
    latest.to_parquet(tmp_path / "t.parquet", index=False)
    assert schema.validate(pd.read_parquet(tmp_path / "t.parquet"), D, "latest") == []


def dup_id(df):
    df.loc[1, "nct_id"] = df.loc[0, "nct_id"]


def label_column(df):
    df["label"] = 0


def status_column(df):
    df["overall_status"] = "COMPLETED"


def category_outside_values(df):
    df.loc[0, "masking"] = "TRIPLE_BLIND"


def null_under_zero_rule(df):
    df["number_of_sites"] = df["number_of_sites"].astype("Int64")
    df.loc[0, "number_of_sites"] = pd.NA


def null_category(df):
    df.loc[0, "gender"] = pd.NA


def indicator_disagrees(df):
    df.loc[0, "max_age_none"] = False  # max age is null for this trial


def negative_count(df):
    df.loc[0, "collaborator_count"] = -1


def object_dtype(df):
    df["phase"] = df["phase"].astype(object)


def wrong_view(df):
    df["view"] = "archive"


def rate_above_one(df):
    df.loc[0, "sponsor_prior_termination_rate"] = 1.5


BREAKERS = [
    (dup_id, "not unique"),
    (label_column, "label, status or why_stopped"),
    (status_column, "label, status or why_stopped"),
    (category_outside_values, "values not allowed"),
    (null_under_zero_rule, "nulls under missing rule zero"),
    (null_category, "nulls under missing rule category"),
    (indicator_disagrees, "null exactly when max_age_none"),
    (negative_count, "below 0"),
    (object_dtype, "is not string"),
    (wrong_view, "view column"),
    (rate_above_one, "above 1"),
]


@pytest.mark.parametrize(("breaker", "message"), BREAKERS, ids=[b.__name__ for b, _ in BREAKERS])
def test_each_break_is_caught(tables, breaker, message):
    df = tables[0].copy()
    breaker(df)
    problems = schema.validate(df, D, "latest")
    assert any(message in p for p in problems), problems


def test_column_order_is_part_of_the_contract(tables):
    df = tables[0]
    cols = list(df.columns)
    cols[-1], cols[-2] = cols[-2], cols[-1]
    assert any("order" in p for p in schema.validate(df[cols], D, "latest"))


def test_latest_always_column_must_match_across_views(tables):
    latest, archive = (t.copy() for t in tables)
    archive.loc[archive["nct_id"] == "NCT90000001", "ta__neoplasms"] = False
    assert any("ta__neoplasms (latest_always)" in p for p in schema.validate_pair(latest, archive, D))


def test_point_in_time_column_must_match_across_views(tables):
    latest, archive = (t.copy() for t in tables)
    archive.loc[0, "sponsor_prior_registered"] = 99
    assert any("sponsor_prior_registered (point_in_time)" in p for p in schema.validate_pair(latest, archive, D))


def test_archive_trials_must_be_in_the_latest_table(tables):
    latest, archive = tables
    assert any("not in the latest table" in p for p in schema.validate_pair(latest.iloc[:1], archive, D))


def test_archive_table_needs_its_view_version(tables):
    archive = tables[1].copy()
    archive["archive_view_version"] = pd.Series(pd.NA, index=archive.index, dtype="string")
    assert any("archive_view_version" in p for p in schema.validate(archive, D, "archive"))


@pytest.mark.skipif(not latest_path(D).exists() or not archive_path(D).exists(),
                    reason="feature tables not built (no data in this checkout)")
def test_built_tables_meet_the_contract():
    latest = pd.read_parquet(latest_path(D))
    archive = pd.read_parquet(archive_path(D))
    assert schema.validate(latest, D, "latest") == []
    assert schema.validate(archive, D, "archive") == []
    assert schema.validate_pair(latest, archive, D) == []

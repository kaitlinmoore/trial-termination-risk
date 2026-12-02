"""Held-out sensitivity flags on synthetic records: far copy, archive filter, COVID overlap."""

import pandas as pd
import pytest

from trial_termination_risk.data.cohort import load_cohort_config
from trial_termination_risk.features import flags


@pytest.mark.parametrize(("start", "end", "want"), [
    ("2019-01-01", "2020-02-29", False),  # ends the day before the window
    ("2019-01-01", "2020-03-01", True),   # ends on the window's first day
    ("2021-12-31", "2023-01-01", True),   # starts on its last day
    ("2022-01-01", "2023-01-01", False),  # starts the day after
    ("2018-01-01", "2024-01-01", True),   # spans it
    (None, "2021-01-01", None),
    ("2020-06-01", None, None),
])
def test_covid_overlap_boundaries(start, end, want):
    out = flags.covid_overlap(pd.Series([start]), pd.Series([end]))[0]
    assert (pd.isna(out) and want is None) or out == want


def test_build_flags(feature_views):
    tables = feature_views["archive"]
    coverage = pd.DataFrame({
        "nct_id": ["NCT90000001", "NCT90000003", "NCT90000009"],
        "role": ["heldout", "drift_dev", "heldout"],
        "archive_date": pd.to_datetime(["2019-03-01", "2019-08-01", None]),
        "delayed_posting": pd.array([False, True, False], dtype="boolean"),
        "status": ["extracted", "extracted", "missing"],
        "missing_reason": [None, None, "no_archive_in_range"],
        "match_version": "archive_match_v3",
    })
    match = pd.DataFrame({"nct_id": ["NCT90000001", "NCT90000003", "NCT90000009"],
                          "archives_skipped": pd.array([1, 0, None], dtype="Int64")})
    out = flags.build_flags(tables, coverage, match, load_cohort_config(), "archive_view_v2").set_index("nct_id")
    assert flags.validate_flags(out.reset_index()) == []
    # Far copy: a moved archive (NCT90000001) or delayed posting (NCT90000003).
    assert out["far_copy"].tolist() == [True, True, False]
    # The archive phase PHASE1/PHASE2 fails the cohort filter.
    assert out.loc["NCT90000001", "archive_filter_pass"] == True
    assert out.loc["NCT90000003", "archive_filter_pass"] == False
    # Archive dates 2019-03-31 to 2020-06-30 overlap the window; 2019-07-31 to 2020-01-31 does not.
    assert out.loc["NCT90000001", "covid_exposed"] == True
    assert out.loc["NCT90000003", "covid_exposed"] == False
    # No archive view: no filter or COVID flag.
    assert pd.isna(out.loc["NCT90000009", "archive_filter_pass"]) and pd.isna(out.loc["NCT90000009", "covid_exposed"])
    counts = flags.coverage_counts(out.reset_index())
    assert counts.loc["heldout", "has_archive_view"] == 1 and counts.loc["heldout", "covid_exposed computed"] == 1
    assert "true" in flags.drift_dev_splits(out.reset_index()).columns

"""Audit measures on a tiny synthetic cohort with hand-checked answers."""

from datetime import date

import pandas as pd
import pytest

from trial_termination_risk.audit import metrics
from trial_termination_risk.data.history_probe import draw_sample


@pytest.fixture
def cohort() -> pd.DataFrame:
    rows = [
        # nct, reg date, status, why_stopped?, last update, start, primary completion, completion
        ("N1", "2010-03-01", "COMPLETED", False, "2013-01-01", "2010-06-01", "2012-01-01", "2012-06-01"),
        ("N2", "2010-05-01", "Terminated", True, "2011-01-01", "2010-06-01", "2010-12-01", "2010-12-01"),
        ("N3", "2010-07-01", "TERMINATED", False, "2011-01-01", "2010-08-01", None, None),
        ("N4", "2010-09-01", "Withdrawn", False, "2010-10-01", None, None, None),
        ("N5", "2019-01-01", "RECRUITING", False, "2019-02-01", "2019-03-01", "2021-06-01", "2022-01-01"),
        ("N6", "2019-02-01", "Unknown status", False, "2019-02-01", "2019-03-01", "2020-05-01", None),
        ("N7", "2019-03-01", "Active, not recruiting", False, "2026-10-01", "2019-04-01", "2025-01-01", "2026-01-01"),
        ("N8", "2019-04-01", "COMPLETED", False, "2022-01-01", "2019-05-01", "2021-01-01", "2021-03-01"),
    ]
    cols = [
        "nct_id", "study_first_submitted_date", "overall_status", "has_why_stopped",
        "last_update_submitted_date", "start_date", "primary_completion_date", "completion_date",
    ]
    return metrics.add_audit_columns(pd.DataFrame(rows, columns=cols))


@pytest.mark.parametrize(
    ("raw", "canon"),
    [
        ("Active, not recruiting", "ACTIVE_NOT_RECRUITING"),
        ("ACTIVE_NOT_RECRUITING", "ACTIVE_NOT_RECRUITING"),
        ("Unknown status", "UNKNOWN"),
        ("UNKNOWN", "UNKNOWN"),
        (None, None),
    ],
)
def test_canonical_status(raw, canon):
    assert metrics.canonical_status(raw) == canon


def test_status_by_year(cohort):
    t = metrics.status_by_year(cohort)
    y2010, y2019 = t.loc[2010], t.loc[2019]
    assert (y2010["completed"], y2010["terminated"], y2010["withdrawn"]) == (1, 2, 1)
    assert y2010["terminated_share_resolved"] == pytest.approx(2 / 3)
    assert y2010["resolved_share"] == pytest.approx(3 / 4)
    assert (y2019["open"], y2019["unknown"], y2019["completed"]) == (2, 1, 1)
    assert y2019["open_share"] == pytest.approx(0.5)
    assert y2019["terminated_share_resolved"] == 0


def test_why_stopped_rate(cohort):
    t = metrics.why_stopped_rate(cohort)
    assert t.loc[2010, "n_terminated"] == 2
    assert t.loc[2010, "why_stopped_share"] == pytest.approx(0.5)


def test_covid_exposure(cohort):
    t = metrics.covid_exposure_latest(cohort)
    # 2019: N5 runs through window; N6 completes in window; N7 runs through; N8 completes in window.
    assert t.loc[2019, "running_in_covid_window"] == pytest.approx(1.0)
    assert t.loc[2019, "completion_in_covid_window"] == pytest.approx(3 / 4)
    # 2010: nothing in the window; N3 and N4 have no end date.
    assert t.loc[2010, "running_in_covid_window"] == 0
    assert t.loc[2010, "end_date_missing"] == pytest.approx(0.5)


def test_covid_window_starts_in_march_2020():
    # The window is 2020-03-01 to 2021-12-31: a trial ending in February 2020 is outside
    # it, one ending on 2020-03-01 is inside, and one starting on 2022-01-01 is outside.
    df = metrics.add_audit_columns(pd.DataFrame({
        "nct_id": ["A", "B", "C"],
        "study_first_submitted_date": ["2018-01-01"] * 3,
        "overall_status": ["COMPLETED"] * 3,
        "start_date": ["2018-06-01", "2018-06-01", "2022-01-01"],
        "primary_completion_date": ["2020-02-29", "2020-03-01", "2023-01-01"],
        "completion_date": [None, None, None],
    }))
    t = metrics.covid_exposure_latest(df)
    assert t.loc[2018, "running_in_covid_window"] == pytest.approx(1 / 3)
    assert t.loc[2018, "completion_in_covid_window"] == pytest.approx(1 / 3)


def test_stale_open(cohort):
    t = metrics.stale_open_by_year(cohort, date(2026, 11, 1))
    assert t.loc[2019, "unknown_share"] == pytest.approx(0.25)
    assert t.loc[2019, "open_not_updated_share"] == pytest.approx(0.25)  # N5 only; N7 is recent


def test_summarize_bands(cohort):
    t = metrics.summarize_bands(cohort, {"train": (2008, 2015), "heldout": (2016, 2020)})
    assert t.loc["train", "n"] == 4
    assert t.loc["heldout", "resolved"] == 1
    assert t.loc["train", "terminated_share_resolved"] == pytest.approx(2 / 3)


def test_draw_sample_is_reproducible_and_spread():
    cohort = pd.DataFrame(
        {
            "nct_id": [f"NCT{i:08d}" for i in range(100)],
            "study_first_submitted_date": [f"{2010 + i % 10}-01-01" for i in range(100)],
        }
    )
    a = draw_sample(cohort, n=20, seed=1)
    b = draw_sample(cohort.sample(frac=1, random_state=3), n=20, seed=1)
    assert a == b  # input order does not matter
    assert len(a) == 20
    years = {2010 + int(x[3:]) % 10 for x in a}
    assert years == set(range(2010, 2020))


def test_external_overlap_by_year():
    from trial_termination_risk.audit.external_overlap import overlap_by_year

    cohort = pd.DataFrame({"nct_id": ["A", "B", "C", "D"], "reg_year": [2014, 2014, 2015, 2016]})
    deposit = pd.DataFrame({"nct_id": ["A", "C", "Z"]})  # Z is outside the cohort
    t = overlap_by_year(cohort, deposit)
    assert t.loc[2014, "in_deposit"] == 1 and t.loc[2014, "share_of_cohort"] == 0.5
    assert t.loc[2015, "in_deposit"] == 1 and t.loc[2016, "in_deposit"] == 0


def test_next_monthly_archive_is_first_of_following_month():
    posted = pd.Series(["2017-01-01", "2017-01-31", "2016-12-15", None])
    got = metrics.next_monthly_archive(posted)
    assert list(got[:3]) == [pd.Timestamp("2017-02-01"), pd.Timestamp("2017-02-01"), pd.Timestamp("2017-01-01")]
    assert pd.isna(got[3])


def test_archive_coverage_counts_and_lags():
    df = pd.DataFrame(
        {
            "nct_id": ["A", "B", "C", "D"],
            "study_first_submitted_date": ["2016-11-20", "2016-12-10", "2017-03-05", "2017-03-20"],
            "study_first_posted_date": ["2016-11-25", "2016-12-15", "2017-03-10", "2017-04-02"],
        }
    )
    df["reg_year"] = pd.to_datetime(df["study_first_submitted_date"]).dt.year
    table = metrics.archive_coverage(df, "2017-01-01")
    # A: first archive 2016-12-01, before the earliest one, so not covered.
    # B: 2017-01-01, covered, 22 days after registration.
    assert table.loc[2016, "covered"] == 1
    assert table.loc[2016, "covered_share"] == pytest.approx(0.5)
    assert table.loc[2016, "lag_days_median"] == 22
    # C: 2017-04-01 (27 days); D: 2017-05-01 (42 days).
    assert table.loc[2017, "covered"] == 2
    assert table.loc[2017, "lag_days_median"] == pytest.approx(34.5)

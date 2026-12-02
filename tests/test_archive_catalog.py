"""Archive catalog and matching tests on synthetic dates (no archive or snapshot needed).

Matching boundaries: a trial posted the day before an archive goes to it; one posted on
an archive's own date goes to the next; one posted on or after the last archive has
none. Plus the match table's contract, the size parser, and the committed catalog.
"""

import re

import pandas as pd
import pytest

from trial_termination_risk.archives import catalog
from trial_termination_risk.data.cohort_table import cohort_table_path
from trial_termination_risk.data.split import load_split
from trial_termination_risk.paths import derived_dir

DATES = ["2017-02-18", "2017-03-09", "2018-04-01"]


def test_first_archive_is_strictly_after_posting():
    posted = pd.Series(pd.to_datetime(
        ["2016-12-01", "2017-02-17", "2017-02-18", "2017-03-08", "2018-03-31", "2018-04-01", "2018-05-01", None]
    ))
    got = catalog.first_archive_after(posted, DATES)
    want = pd.to_datetime(
        ["2017-02-18", "2017-02-18", "2017-03-09", "2017-03-09", "2018-04-01", None, None, None]
    )
    assert list(got.dt.strftime("%Y-%m-%d").fillna("none")) == list(want.strftime("%Y-%m-%d").fillna("none"))


def test_unsorted_catalog_dates_give_the_same_match():
    posted = pd.Series(pd.to_datetime(["2017-02-20"]))
    assert catalog.first_archive_after(posted, list(reversed(DATES)))[0] == pd.Timestamp("2017-03-09")


@pytest.fixture
def cohort():
    return pd.DataFrame({
        "nct_id": ["NCT1", "NCT2", "NCT3", "NCT4", "NCT5"],
        "role": ["train", "heldout", "heldout", "drift_dev", "drift_dev"],
        "registration_year": [2014, 2017, 2017, 2019, 2019],
        "study_first_submitted_date": pd.to_datetime(["2014-01-01", "2017-02-10", "2017-02-15", "2018-03-20", "2019-01-02"]),
        "study_first_posted_date": pd.to_datetime(["2014-01-05", "2017-02-13", "2017-02-18", "2018-03-25", "2019-01-03"]),
    })


def test_match_covers_only_the_archive_roles(cohort):
    match = catalog.match_trials(cohort, DATES)
    assert list(match.columns) == list(catalog.MATCH_COLUMNS)
    assert list(match["nct_id"]) == ["NCT2", "NCT3", "NCT4", "NCT5"]
    by_id = match.set_index("nct_id")
    assert by_id.loc["NCT2", "archive_date"] == pd.Timestamp("2017-02-18")
    assert by_id.loc["NCT2", "lag_days"] == 5
    assert by_id.loc["NCT3", "archive_date"] == pd.Timestamp("2017-03-09")  # posted on the archive date
    assert by_id.loc["NCT3", "lag_days"] == 19
    assert by_id.loc["NCT4", "archive_date"] == pd.Timestamp("2018-04-01")
    assert pd.isna(by_id.loc["NCT5", "archive_date"]) and pd.isna(by_id.loc["NCT5", "lag_days"])  # after the last
    assert catalog.validate_match(match, cohort, DATES) == []


def test_validate_match_catches_broken_tables(cohort):
    match = catalog.match_trials(cohort, DATES)
    assert catalog.validate_match(match.iloc[1:], cohort, DATES)  # a trial missing
    dup = pd.concat([match, match.iloc[:1]], ignore_index=True)
    assert any("unique" in p for p in catalog.validate_match(dup, cohort, DATES))
    bad = match.copy()
    bad.loc[0, "lag_days"] = 0
    assert any("positive" in p for p in catalog.validate_match(bad, cohort, DATES))
    assert catalog.validate_match(match, cohort, DATES[:2])  # an archive date not in the catalog


def test_posted_on_archive_date_and_needed(cohort):
    in_roles = cohort[cohort["role"].isin(catalog.MATCH_ROLES)]
    assert catalog.posted_on_archive_date(in_roles["study_first_posted_date"], DATES) == 1
    archives = [catalog.Archive(d, i, "600 MB", 52, f"https://example.org/{i}") for i, d in enumerate(DATES)]
    marked = catalog.set_needed(archives, catalog.match_trials(cohort, DATES))
    assert [(a.needed, a.serves) for a in marked] == [(True, 1), (True, 1), (True, 1)]


def test_lag_summary_by_role(cohort):
    s = catalog.lag_summary(catalog.match_trials(cohort, DATES), "role")
    assert s.loc["heldout", "n"] == 2 and s.loc["heldout", "lag_median"] == 12
    assert s.loc["drift_dev", "matched"] == 1 and s.loc["drift_dev", "lag_max"] == 7


def test_listed_size_bytes():
    assert catalog.listed_size_bytes("622 MB") == 622 * 1024**2
    assert catalog.listed_size_bytes("1.1 GB") == int(1.1 * 1024**3)
    with pytest.raises(ValueError):
        catalog.listed_size_bytes("about a gig")


def test_read_archive_list(tmp_path):
    path = tmp_path / "list.csv"
    path.write_text(
        "archive_date,aact_snapshot_id,listed_size,text_files,download_url\n"
        "2017-03-09,400,625 MB,52,https://example.org/400\n"
        "2017-02-18,419,622 MB,52,https://example.org/419\n",
        encoding="utf-8",
    )
    archives = catalog.read_archive_list(path)
    assert [a.date for a in archives] == ["2017-02-18", "2017-03-09"]
    assert archives[0].aact_id == 419 and archives[0].needed is None


def test_committed_catalog():
    archives = catalog.load_catalog()
    dates = [a.date for a in archives]
    assert len(archives) == 48 and dates == sorted(set(dates))
    assert dates[0] == "2017-01-05" and dates[-1] == "2020-12-01"
    assert all(isinstance(a.needed, bool) for a in archives)
    assert all(re.fullmatch(r"https://aact\.ctti-clinicaltrials\.org/snapshots/flat/\d+/download", a.url) for a in archives)
    for a in archives:
        if a.downloaded:
            assert a.sha256 and len(a.sha256) == 64 and a.bytes and a.tables
    first = next(a for a in archives if a.date == "2017-02-18")
    assert first.downloaded and first.tables == 40


def test_built_match_meets_its_contract():
    """Data-dependent: the written match table against the built cohort table."""
    snapshot = load_split().snapshot_date
    match_path = derived_dir() / f"{catalog.MATCH_TABLE}.parquet"
    if not (match_path.exists() and cohort_table_path(snapshot).exists()):
        pytest.skip("archive match or cohort table not built")
    cohort = pd.read_parquet(cohort_table_path(snapshot))
    match = pd.read_parquet(match_path)
    assert catalog.validate_match(match, cohort, [a.date for a in catalog.load_catalog()]) == []


def test_delayed_posting_flag_at_its_boundary():
    lag = pd.Series([0, 59, 60, 61, 400, None], dtype="Int64")
    flagged = catalog.is_delayed(lag, 60)
    assert list(flagged.iloc[:5]) == [False, False, False, True, True]  # exactly the threshold is not delayed
    assert pd.isna(flagged.iloc[5])


def test_match_v2_adds_posting_lag_and_flag(cohort):
    late = cohort.copy()
    late.loc[late["nct_id"] == "NCT4", "study_first_submitted_date"] = pd.Timestamp("2018-01-24")  # 60 days
    late.loc[late["nct_id"] == "NCT2", "study_first_submitted_date"] = pd.Timestamp("2016-12-14")  # 61 days
    v1 = catalog.match_trials(late, DATES)
    v2 = catalog.match_v2(v1, late, 60)
    assert list(v2.columns) == list(catalog.MATCH_V2_COLUMNS)
    assert v2[list(catalog.MATCH_COLUMNS)].equals(v1)  # v1's columns unchanged
    by_id = v2.set_index("nct_id")
    assert by_id.loc["NCT4", "posting_lag_days"] == 60 and not by_id.loc["NCT4", "delayed_posting"]
    assert by_id.loc["NCT2", "posting_lag_days"] == 61 and by_id.loc["NCT2", "delayed_posting"]
    assert catalog.validate_match_v2(v2, late, DATES, 60) == []
    assert catalog.validate_match_v2(v2, late, DATES, 30)  # flag no longer follows the threshold
    assert catalog.validate_match_v2(v2.drop(columns="delayed_posting"), late, DATES, 60)


def test_flagged_by_threshold_counts_all_roles(cohort):
    t = catalog.flagged_by_threshold(cohort, thresholds=(1, 3))
    assert t.loc["> 1 days", "all"] == 4 and t.loc["> 3 days", "all"] == 2  # lags 4, 3, 3, 5, 1


def test_committed_view_config():
    assert catalog.load_delayed_posting_threshold() > 0


def test_built_match_v2_meets_its_contract():
    """Data-dependent: the written match v2 against the built cohort table and the config threshold."""
    snapshot = load_split().snapshot_date
    path = derived_dir() / f"{catalog.MATCH_TABLE_V2}.parquet"
    if not (path.exists() and cohort_table_path(snapshot).exists()):
        pytest.skip("archive match v2 or cohort table not built")
    cohort = pd.read_parquet(cohort_table_path(snapshot))
    match = pd.read_parquet(path)
    dates = [a.date for a in catalog.load_catalog()]
    assert catalog.validate_match_v2(match, cohort, dates, catalog.load_delayed_posting_threshold()) == []

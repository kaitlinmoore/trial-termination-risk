"""Aggregate audit measures on the cohort, by registration year.

Each function takes the cohort table (one row per trial) and returns a small table of
counts or shares. Nothing here crosses a candidate feature with the label: the only
label-derived quantity is the terminated share among resolved trials, which is a status
count. That keeps the audit inside the held-out rule (status counts and metadata only).

Statuses are canonicalized first because AACT has spelled them both as
'Active, not recruiting' and 'ACTIVE_NOT_RECRUITING' across releases.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

# Shared with the data layer so the audit and the cohort table read statuses the same way.
from trial_termination_risk.data.cohort import canonical_status

# Status groups. "resolved" means the trial has an RQ1 label (completed or terminated).
RESOLVED = {"COMPLETED", "TERMINATED"}
OPEN = {"NOT_YET_RECRUITING", "RECRUITING", "ENROLLING_BY_INVITATION", "ACTIVE_NOT_RECRUITING"}
STATUS_GROUPS = {
    "COMPLETED": "completed",
    "TERMINATED": "terminated",
    "WITHDRAWN": "withdrawn",
    "SUSPENDED": "suspended",
    "UNKNOWN": "unknown",
    **{s: "open" for s in OPEN},
}

# COVID window, both ends inclusive. Set in docs/methodology.md (2020-03-01 to 2021-12-31);
# the audit's descriptive measure uses the same window as the evaluation strata.
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-12-31")


def add_audit_columns(cohort: pd.DataFrame) -> pd.DataFrame:
    """Registration year, canonical status and status group, added to a copy."""
    out = cohort.copy()
    out["reg_year"] = pd.to_datetime(out["study_first_submitted_date"]).dt.year
    out["status"] = out["overall_status"].map(canonical_status)
    out["status_group"] = out["status"].map(lambda s: STATUS_GROUPS.get(s, "other"))
    return out


def status_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """H1/H2: counts per status group and year, with resolved and open shares.

    terminated_share_resolved = terminated / (terminated + completed). Across years it
    is the censoring signature: in recent years only fast-resolving trials have a
    label, and terminated trials tend to resolve fast, so the share is inflated there.
    """
    counts = pd.crosstab(df["reg_year"], df["status_group"])
    for col in ["completed", "terminated", "withdrawn", "suspended", "unknown", "open", "other"]:
        if col not in counts:
            counts[col] = 0
    counts = counts[["completed", "terminated", "withdrawn", "suspended", "unknown", "open", "other"]]
    out = counts.copy()
    out["n"] = counts.sum(axis=1)
    resolved = counts["completed"] + counts["terminated"]
    out["resolved_share"] = resolved / out["n"]
    out["open_share"] = counts["open"] / out["n"]
    out["unresolved_share"] = 1 - resolved / out["n"] - counts["withdrawn"] / out["n"]
    out["terminated_share_resolved"] = counts["terminated"] / resolved.where(resolved > 0)
    return out


def why_stopped_rate(df: pd.DataFrame) -> pd.DataFrame:
    """H1: share of terminated trials with a non-empty 'why stopped' (non-null rate only)."""
    term = df[df["status_group"] == "terminated"]
    return term.groupby("reg_year")["has_why_stopped"].agg(n_terminated="size", why_stopped_share="mean")


def update_lag(df: pd.DataFrame, snapshot: date) -> pd.DataFrame:
    """H5: days from last update to the snapshot, by status group (quantiles in years)."""
    lag_years = (pd.Timestamp(snapshot) - pd.to_datetime(df["last_update_submitted_date"])).dt.days / 365.25
    tmp = df.assign(lag_years=lag_years)
    q = tmp.groupby("status_group")["lag_years"].quantile([0.25, 0.5, 0.75, 0.9]).unstack()
    q.columns = [f"p{int(c * 100)}" for c in q.columns]
    q["n"] = tmp.groupby("status_group").size()
    q["share_over_2y"] = tmp.groupby("status_group")["lag_years"].apply(lambda s: (s > 2).mean())
    return q


def stale_open_by_year(df: pd.DataFrame, snapshot: date, years: float = 2.0) -> pd.DataFrame:
    """H5: per year, unknown-status share and share of open trials not updated in `years`."""
    lag = (pd.Timestamp(snapshot) - pd.to_datetime(df["last_update_submitted_date"])).dt.days / 365.25
    tmp = df.assign(stale=(lag > years) & (df["status_group"] == "open"))
    g = tmp.groupby("reg_year")
    return pd.DataFrame(
        {
            "n": g.size(),
            "unknown_share": g["status_group"].apply(lambda s: (s == "unknown").mean()),
            "open_not_updated_share": g["stale"].mean(),
        }
    )


def covid_exposure_latest(df: pd.DataFrame) -> pd.DataFrame:
    """COVID exposure (a), latest record only, by year. Measurement, not an exclusion rule.

    completion_in_covid_window: primary completion or completion date falls in the window
    (COVID_START to COVID_END, 2020-03-01 to 2021-12-31).
    running_in_window: the interval from start (registration date if start is missing)
    to the later of the two completion dates overlaps the window.
    """
    start = pd.to_datetime(df["start_date"]).fillna(pd.to_datetime(df["study_first_submitted_date"]))
    pcd = pd.to_datetime(df["primary_completion_date"])
    cd = pd.to_datetime(df["completion_date"])
    end = pd.concat([pcd, cd], axis=1).max(axis=1)

    def in_window(s: pd.Series) -> pd.Series:
        return (s >= COVID_START) & (s <= COVID_END)

    tmp = df.assign(
        completion_in_window=in_window(pcd) | in_window(cd),
        running_in_window=(start <= COVID_END) & (end >= COVID_START),
        end_missing=end.isna(),
    )
    g = tmp.groupby("reg_year")
    return pd.DataFrame(
        {
            "n": g.size(),
            "completion_in_covid_window": g["completion_in_window"].mean(),
            "running_in_covid_window": g["running_in_window"].mean(),
            "end_date_missing": g["end_missing"].mean(),
        }
    )


def date_type_actual_shares(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """H3 partial: per year, share of trials whose *_type field says ACTUAL.

    AACT keeps only the latest record. A field marked ACTUAL has been overwritten since
    registration (anticipated enrollment became actual enrollment, and so on), which
    bounds how much of the cohort the latest value would leak for.
    """
    g = df.groupby("reg_year")
    return pd.DataFrame({c: g[c].apply(lambda s: s.astype(str).str.upper().eq("ACTUAL").mean()) for c in cols})


def next_monthly_archive(posted: pd.Series) -> pd.Series:
    """Date of the first AACT monthly archive that can contain a record first posted on `posted`.

    AACT's permanent monthly archives are dated the 1st of each month. A record posted
    during a month first appears in the archive dated the 1st of the following month,
    so this is the first day of the month after the posting date. A record posted on
    the 1st itself is also pushed to the next month, because whether that day's export
    caught it is not knowable from the data.
    """
    dates = pd.to_datetime(posted)
    return (dates.dt.to_period("M") + 1).dt.to_timestamp()


def archive_coverage(df: pd.DataFrame, earliest_archive: str) -> pd.DataFrame:
    """Point-in-time coverage from AACT monthly archives, by registration year.

    A trial is covered near registration when the first monthly archive after its first
    posting exists (on or after `earliest_archive`). For covered trials, the lag from
    registration (first submitted) to that archive says how close to as-registered the
    archived record is; it is an upper bound on the edits that could have slipped in.
    Trials posted before the earliest archive appear first in a later archive, which
    gives a point-in-time view but not an as-registered one.
    """
    first = next_monthly_archive(df["study_first_posted_date"])
    lag_days = (first - pd.to_datetime(df["study_first_submitted_date"])).dt.days
    covered = first >= pd.Timestamp(earliest_archive)
    tmp = df.assign(covered=covered, lag_days=lag_days.where(covered))
    g = tmp.groupby("reg_year")
    return pd.DataFrame(
        {
            "n": g.size(),
            "covered": g["covered"].sum(),
            "covered_share": g["covered"].mean(),
            "lag_days_median": g["lag_days"].median(),
            "lag_days_p90": g["lag_days"].quantile(0.9),
        }
    )


def length_summary(lengths: pd.Series) -> dict[str, float]:
    """D4: character-length distribution and a rough token estimate (chars / 4)."""
    s = lengths.dropna()
    return {
        "n_with_text": int(s.size),
        "chars_p10": float(s.quantile(0.10)),
        "chars_median": float(s.median()),
        "chars_p90": float(s.quantile(0.90)),
        "chars_max": float(s.max()),
        "chars_total": float(s.sum()),
        "tokens_est_median": float(s.median() / 4),
        "tokens_est_total": float(s.sum() / 4),
    }


def summarize_bands(df: pd.DataFrame, bands: dict[str, tuple[int, int]]) -> pd.DataFrame:
    """Per-band n, resolved share, terminated share among resolved, COVID exposure (a)."""
    rows = []
    status = status_by_year(df)
    covid = covid_exposure_latest(df)
    for name, (lo, hi) in bands.items():
        s = status.loc[(status.index >= lo) & (status.index <= hi)]
        c = covid.loc[(covid.index >= lo) & (covid.index <= hi)]
        n = s["n"].sum()
        resolved = s["completed"].sum() + s["terminated"].sum()
        rows.append(
            {
                "band": name,
                "years": f"{lo}-{hi}",
                "n": int(n),
                "resolved": int(resolved),
                "resolved_share": resolved / n if n else float("nan"),
                "terminated_share_resolved": s["terminated"].sum() / resolved if resolved else float("nan"),
                "covid_a_running": (c["running_in_covid_window"] * c["n"]).sum() / c["n"].sum() if n else float("nan"),
                "covid_a_completion": (c["completion_in_covid_window"] * c["n"]).sum() / c["n"].sum() if n else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("band")

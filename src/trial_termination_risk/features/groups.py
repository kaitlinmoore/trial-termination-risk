"""Feature groups: one function per group, each run on one view of the trials.

A view is a dict of tables in the archive view's layout (`archives/extract.TABLE_COLUMNS`,
canonical values from `archives/mapping.py`): either the archive view itself
(`archives/view.load_archive_view`) or the latest record read from the pinned snapshot
through the same extraction code (`archives/drift.latest_tables`). Because both views
share one layout and one vocabulary, the group functions don't know or care which view
they are given; that is what makes the two feature tables comparable column by column.

Each function takes `(tables, ids)` and returns one row per id (index `nct_id`, sorted)
with exactly the columns the dictionary lists for its group, in the contract's dtypes:
categories as strings with a MISSING level, counts as nullable integers, indicators as
plain booleans. Trials with no rows in a child table get the "none listed" value (0 or
false), because an absent row means the record lists nothing.

Therapeutic area is different: its function takes the latest record's browse terms
whatever the view (source `latest_always`). Sponsor history lives in
`sponsor_history.py` (source `point_in_time`).

Nothing here reads a label or a status.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from trial_termination_risk.archives.drift import coarse_class, outcome_counts
from trial_termination_risk.data.cohort import canonical_phase, is_missing
from trial_termination_risk.features.criteria import criteria_counts
from trial_termination_risk.features.dictionary import (
    MISSING_LEVEL,
    Dictionary,
    multi_hot_column,
)

COHORT_PHASES = ("PHASE2", "PHASE2/PHASE3", "PHASE3")
YES_NO = {"t": "YES", "f": "NO"}
# Age units the registry uses, in years. A year is 365.25 days.
AGE_UNITS = {"year": 1.0, "month": 1 / 12, "week": 7 / 365.25, "day": 1 / 365.25, "hour": 1 / 8766,
             "minute": 1 / 525960}
_AGE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(year|month|week|day|hour|minute)s?\s*$", re.IGNORECASE)
_NO_LIMIT = {"", "N/A", "NA", "NONE"}


def _index(ids) -> pd.Index:
    return pd.Index(sorted(set(ids)), name="nct_id")


def _one_row(tables: dict[str, pd.DataFrame], table: str, idx: pd.Index) -> pd.DataFrame:
    """A one-row-per-trial table reindexed on `idx` (trials without a row get NULLs)."""
    return tables[table].drop_duplicates("nct_id").set_index("nct_id").reindex(idx)


def category(values: pd.Series) -> pd.Series:
    """Canonical category values with NULL as the MISSING level."""
    out = values.astype(object).map(lambda v: MISSING_LEVEL if is_missing(v) or str(v).strip() == "" else str(v))
    return out.astype("string")


def yes_no(values: pd.Series) -> pd.Series:
    """t/f flags as YES/NO, NULL as MISSING."""
    out = values.astype(object).map(lambda v: MISSING_LEVEL if is_missing(v) else YES_NO.get(str(v), str(v)))
    return out.astype("string")


def phase_level(value: object) -> str:
    """The cohort's phases as themselves, any other phase as OTHER, NULL as MISSING."""
    p = canonical_phase(value)
    if p is None:
        return MISSING_LEVEL
    p = p.replace("EARLYPHASE1", "EARLY_PHASE1")
    return p if p in COHORT_PHASES else "OTHER"


def multi_hot(sets: pd.Series, name: str, values: tuple[str, ...]) -> pd.DataFrame:
    """One boolean column per value from a Series of value sets (an empty set for none).

    A value outside `values` raises: a new vocabulary item is a dictionary change, not
    something to drop silently.
    """
    unknown = set().union(*sets) - set(values) if len(sets) else set()
    if unknown:
        raise ValueError(f"{name}: values not in the dictionary: {sorted(unknown)}")
    return pd.DataFrame({multi_hot_column(name, v): sets.map(lambda s, v=v: v in s).astype(bool) for v in values},
                        index=sets.index)


def _sets(rows: pd.DataFrame, column: str, idx: pd.Index, transform=None) -> pd.Series:
    """Per trial, the set of non-null values of `column` in a child table (empty set when none)."""
    vals = rows[["nct_id", column]].dropna()
    if transform is not None:
        vals = vals.assign(**{column: vals[column].map(transform)}).dropna()
    grouped = vals.groupby("nct_id")[column].agg(lambda s: frozenset(map(str, s)))
    return grouped.reindex(idx).map(lambda s: s if isinstance(s, frozenset) else frozenset())


def parse_age(value: object) -> tuple[float | None, bool]:
    """Age text to (years, no_limit). '18 Years' -> (18.0, False); 'N/A' or NULL -> (None, True).

    Unparseable text raises, so a new spelling is seen rather than read as "no limit".
    """
    if is_missing(value) or str(value).strip().upper() in _NO_LIMIT:
        return None, True
    m = _AGE.match(str(value))
    if not m:
        raise ValueError(f"age not understood: {value!r}")
    return float(m.group(1)) * AGE_UNITS[m.group(2).lower()], False


def _ages(values: pd.Series, prefix: str) -> pd.DataFrame:
    parsed = [parse_age(v) for v in values]
    return pd.DataFrame({
        f"{prefix}_age_years": pd.array([y for y, _ in parsed], dtype="Float64"),
        f"{prefix}_age_none": np.array([n for _, n in parsed], dtype=bool),
    }, index=values.index)


def design(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """Phase, allocation, masking, intervention model, primary purpose, intervention types, arms."""
    idx = _index(ids)
    s = _one_row(tables, "studies", idx)
    g = _one_row(tables, "designs", idx)
    out = pd.DataFrame(index=idx)
    out["phase"] = s["phase"].astype(object).map(phase_level).astype("string")
    for c in ("allocation", "masking", "intervention_model", "primary_purpose"):
        out[c] = category(g[c])
    types = _sets(tables["interventions"], "intervention_type", idx)
    out = out.join(multi_hot(types, "intervention_type", d.feature("intervention_type").values))
    out["number_of_arms"] = pd.to_numeric(s["number_of_arms"], errors="coerce").astype("Int64")
    return out


def eligibility(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """Ages (with no-limit indicators), gender, healthy volunteers, criteria counts and length."""
    idx = _index(ids)
    e = _one_row(tables, "eligibilities", idx)
    out = pd.DataFrame(index=idx)
    out = out.join(_ages(e["minimum_age"], "min")).join(_ages(e["maximum_age"], "max"))
    out["gender"] = category(e["gender"])
    out["healthy_volunteers"] = yes_no(e["healthy_volunteers"])
    out = out.join(criteria_counts(e["criteria"]))
    return out[[c for f in d.by_group("eligibility") for c in f.columns]]


def scale(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """Enrollment and its type, number of sites (facility rows), countries not marked removed."""
    idx = _index(ids)
    s = _one_row(tables, "studies", idx)
    out = pd.DataFrame(index=idx)
    out["enrollment"] = pd.to_numeric(s["enrollment"], errors="coerce").astype("Int64")
    out["enrollment_type"] = category(s["enrollment_type"])
    out["number_of_sites"] = tables["facilities"].groupby("nct_id").size().reindex(idx).fillna(0).astype("Int64")
    co = tables["countries"]
    kept = co[(co["removed"].astype("string") != "t").fillna(True)]
    out["number_of_countries"] = kept.groupby("nct_id")["name"].nunique().reindex(idx).fillna(0).astype("Int64")
    return out


def timing(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """Planned duration, start to primary completion, as written in this view.

    Dates arrive canonical: a month-only date is the last day of its month in both views
    (`mapping.canonical_dates` for archives; the pinned snapshot writes it so). The
    duration is then accurate to about a month, which `planned_duration_month_only` says.
    """
    idx = _index(ids)
    s = _one_row(tables, "studies", idx)
    start = pd.to_datetime(s["start_date"])
    pc = pd.to_datetime(s["primary_completion_date"])
    out = pd.DataFrame(index=idx)
    out["planned_duration_days"] = (pc - start).dt.days.astype("Int64")
    month_only = (s["start_date_month_only"].astype("boolean").fillna(False)
                  | s["primary_completion_date_month_only"].astype("boolean").fillna(False))
    out["planned_duration_month_only"] = (month_only & out["planned_duration_days"].notna()).astype(bool)
    return out


def outcomes(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """Number of primary and of secondary outcomes, with the no-outcomes-listed indicator.

    Counted from `design_outcomes` rows by type (`drift.outcome_counts`, so the feature
    and the drift field count the same way). A record that lists no outcomes of any type
    is a gap, not a trial with zero outcomes: both counts are null and
    `outcomes_none_listed` is true. A record with outcomes but none secondary has a
    secondary count of 0.
    """
    idx = _index(ids)
    primary, secondary = outcome_counts(tables, idx)
    none_listed = ~idx.isin(tables["design_outcomes"]["nct_id"].dropna())
    out = pd.DataFrame(index=idx)
    out["primary_outcome_count"] = primary.mask(none_listed)
    out["secondary_outcome_count"] = secondary.mask(none_listed)
    out["outcomes_none_listed"] = np.asarray(none_listed, dtype=bool)
    return out


def oversight(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """DMC and the two FDA-regulated flags, each YES / NO / MISSING."""
    idx = _index(ids)
    s = _one_row(tables, "studies", idx)
    return pd.DataFrame({c: yes_no(s[c]) for c in ("has_dmc", "is_fda_regulated_drug", "is_fda_regulated_device")},
                        index=idx)


def sponsors(tables: dict[str, pd.DataFrame], ids, d: Dictionary) -> pd.DataFrame:
    """Collaborator count and coarse collaborator classes (INDUSTRY, NIH, FED, OTHER)."""
    idx = _index(ids)
    sp = tables["sponsors"]
    collab = sp[sp["lead_or_collaborator"] == "collaborator"]
    out = pd.DataFrame(index=idx)
    out["collaborator_count"] = collab.groupby("nct_id").size().reindex(idx).fillna(0).astype("Int64")
    classes = _sets(collab, "agency_class", idx, transform=coarse_class)
    return out.join(multi_hot(classes, "collaborator_class", d.feature("collaborator_class").values))


def therapeutic_area(browse: pd.DataFrame, ids, d: Dictionary) -> pd.DataFrame:
    """Top-level MeSH categories from browse terms (always the latest record's), plus no-MeSH.

    `browse` has nct_id and mesh_term rows (mesh-list and mesh-ancestor alike). A trial
    gets a category when any term equals its heading; pooled headings, and terms that
    hit no heading at all, give `other`.
    """
    idx = _index(ids)
    cfg = d.raw["therapeutic_area"]
    heading_to_key = {v: k for k, v in cfg["categories"].items()}
    pooled = set(cfg["pooled_as_other"])
    b = browse[browse["nct_id"].isin(idx)].dropna(subset=["mesh_term"])
    terms = b.groupby("nct_id")["mesh_term"].agg(frozenset).reindex(idx)
    has_terms = terms.notna()
    terms = terms.map(lambda s: s if isinstance(s, frozenset) else frozenset())

    def keys(ts: frozenset) -> frozenset:
        hit = {heading_to_key[t] for t in ts if t in heading_to_key}
        if ts and (not hit or ts & pooled):
            hit.add("other")
        return frozenset(hit)

    out = multi_hot(terms.map(keys), "ta", d.feature("ta").values)
    out["ta_no_mesh"] = (~has_terms).astype(bool)
    return out


VIEW_GROUPS = {"design": design, "eligibility": eligibility, "scale": scale, "timing": timing,
               "outcomes": outcomes, "oversight": oversight, "sponsors": sponsors}

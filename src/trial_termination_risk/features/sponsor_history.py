"""Point-in-time sponsor history: each trial's sponsor track record at its registration date.

Two parts.

**Sponsor key.** Lead sponsor names are free text (about 6,000 spellings in the
population). `normalize_name` applies rules: accents and case dropped, `&` read as
"and", punctuation removed, trailing legal suffixes (Inc, Ltd, GmbH, A/S, ...) dropped.
It also undoes a registry habit that matters for point-in-time work. When a company is
acquired, its old records are often renamed in place ("Wyeth is now a wholly owned
subsidiary of Pfizer", "Genzyme, a Sanofi Company", "AbbVie (prior sponsor, Abbott)").
Those clauses are written after registration, so the rule cuts them back to the entity
that registered the trial ("wyeth", "genzyme", "abbott"). A curated alias file
(`configs/sponsor_aliases_v1.csv`) then maps the remaining variants of the largest
sponsors to one key. It merges spellings and long-standing divisions only; companies
acquired during the 2008-2018 window keep their own key, because merging them would
give a trial history its sponsor didn't have at the time.

**History.** For each target trial T with registration date r and sponsor key S, over
the population (every industry Phase 2/3 interventional trial in the pinned snapshot,
any registration date):

- `sponsor_prior_registered`: population trials of S registered strictly before r.
- `sponsor_prior_resolved`: of those, trials completed or terminated whose resolution
  date (completion date, else primary completion date, from the latest record) is at
  least `buffer_days` before r (feature v2: 90 days, for the registry's reporting lag;
  v1: strictly before r). A trial registered after it resolved (retrospective
  registration) counts from its registration date, since it wasn't public earlier. A
  trial still running then doesn't count.
- `sponsor_prior_termination_rate`: terminated over resolved, smoothed toward the
  pooled rate at r: (terminated + m * pooled) / (resolved + m), m pseudo-trials. The
  pooled rate uses the same rule over all sponsors, so it too is point in time.

T itself never counts (strictly before), nor does any trial registered on or after r.
The values depend only on r and S, so they are the same in both views.

Limitations, stated in the methodology: names and statuses are read from the latest
record (a rename the rule can't undo, such as Merck's legacy trials now under "Merck
Sharp & Dohme LLC" or "Organon", merges or splits histories); resolution dates are
actual dates, and the registry may have shown the status change later than that. The
90-day buffer (v2) allows for that lag; a status first shown more than 90 days after
the resolution date can still enter a history early. The lag itself is not measured.
"""

from __future__ import annotations

import csv
import dataclasses
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from trial_termination_risk.data.cohort import (
    CohortConfig,
    canonical_status,
    filter_cohort,
)
from trial_termination_risk.paths import CONFIG_DIR

ALIAS_PATH = CONFIG_DIR / "sponsor_aliases_v1.csv"
ALIAS_COLUMNS = ("normalized_name", "sponsor_key", "relation", "note")
RELATIONS = ("variant", "rename", "division")
RESOLVED = {"COMPLETED": 0, "TERMINATED": 1}

# Trailing words dropped from a normalized name: legal forms, and the "and"/"the" left behind.
LEGAL_SUFFIXES = frozenset({
    "inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "ltda", "limited", "llc", "lp", "llp",
    "plc", "gmbh", "ag", "sa", "spa", "srl", "sprl", "sarl", "bv", "bvba", "nv", "ab", "as", "aps", "kk", "gk",
    "sas", "sl", "oy", "pty", "pvt", "se", "kgaa", "ulc", "lc", "uc", "the", "and",
})
# Multi-letter forms written with spaces after punctuation is removed ("A/S" -> "a s").
_SPACED_FORMS = re.compile(r"\b(l l c|l l p|s p r l|s p a|s a s|s a r l|s a|a s|k k|n v|b v|s r l|l p|p l c)\b")
# Clauses added to old records after an acquisition or rename, cut from the name.
_LATER_CLAUSES = (
    re.compile(r"[,\s]+(?:which\s+)?(?:is\s+)?(?:now\s+)?(?:an?\s+)?(?:wholly[\s-]+owned\s+)?"
               r"(?:subsidiary|affiliate|division|unit|member)\b.*$", re.IGNORECASE),
    re.compile(r"\s+(?:is\s+)?now\s+(?:a\s+|part\s+of\b).*$", re.IGNORECASE),
    re.compile(r"\s+has\s+merged\s+with\b.*$", re.IGNORECASE),
    re.compile(r",\s+an?\s+[^,]{1,60}?\s+company\b.*$", re.IGNORECASE),
    re.compile(r"\s+operating\s+as\b.*$", re.IGNORECASE),
)
_PRIOR_SPONSOR = re.compile(r"\(\s*prior\s+sponsor\s*,?\s*([^)]+)\)", re.IGNORECASE)


def registering_name(name: str) -> str:
    """The name with clauses written after registration removed.

    "AbbVie (prior sponsor, Abbott)" -> "Abbott"; "Genzyme, a Sanofi Company" -> "Genzyme";
    "Wyeth is now a wholly owned subsidiary of Pfizer" -> "Wyeth".
    """
    prior = _PRIOR_SPONSOR.search(name)
    if prior:
        return prior.group(1).strip()
    out = name
    for pattern in _LATER_CLAUSES:
        cut = pattern.sub("", out).strip(" ,;")
        if cut:
            out = cut
    return out


def normalize_name(name: object) -> str | None:
    """Rule-based sponsor key: later clauses cut, ASCII, lower case, no punctuation, no legal suffix."""
    if name is None or name is pd.NA or (isinstance(name, float) and np.isnan(name)) or not str(name).strip():
        return None
    text = registering_name(str(name))
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    text = _SPACED_FORMS.sub(lambda m: m.group(0).replace(" ", ""), text)
    tokens = text.split()
    while len(tokens) > 1 and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    while len(tokens) > 1 and tokens[0] == "the":
        tokens.pop(0)
    return " ".join(tokens) or None


@dataclass(frozen=True)
class Aliases:
    """Normalized name -> sponsor key, from the curated alias file."""

    mapping: dict[str, str]

    def key(self, name: object) -> str | None:
        n = normalize_name(name)
        return None if n is None else self.mapping.get(n, n)


def load_aliases(path: Path | None = None) -> Aliases:
    """Read and check the alias file: known columns and relations, one key per name, keys are final."""
    path = path or ALIAS_PATH
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["normalized_name"].startswith("#")]
    problems = []
    if rows and tuple(rows[0]) != ALIAS_COLUMNS:
        problems.append(f"columns are {list(rows[0])}, expected {list(ALIAS_COLUMNS)}")
    mapping: dict[str, str] = {}
    for r in rows:
        name, key = r["normalized_name"], r["sponsor_key"]
        if r["relation"] not in RELATIONS:
            problems.append(f"{name}: relation {r['relation']!r} not in {RELATIONS}")
        if normalize_name(name) != name:
            problems.append(f"{name}: not in normalized form ({normalize_name(name)!r})")
        if name in mapping and mapping[name] != key:
            problems.append(f"{name}: mapped to two keys")
        mapping[name] = key
    chained = sorted(k for k in set(mapping.values()) if mapping.get(k, k) != k)
    if chained:
        problems.append(f"keys that are themselves mapped elsewhere: {chained}")
    if problems:
        raise ValueError("sponsor alias file is malformed:\n- " + "\n- ".join(problems))
    return Aliases(mapping)


def resolution_dates(population: pd.DataFrame) -> pd.Series:
    """When each resolved population trial's outcome became knowable: max(registration, resolution).

    Resolution is the completion date, else the primary completion date. NaT for trials
    that are not completed or terminated, or have neither date.
    """
    status = population["overall_status"].astype(object).map(canonical_status)
    done = pd.to_datetime(population["completion_date"]).fillna(pd.to_datetime(population["primary_completion_date"]))
    reg = pd.to_datetime(population["study_first_submitted_date"])
    known = pd.concat([reg, done], axis=1).max(axis=1, skipna=False)
    return known.where(status.isin(RESOLVED) & done.notna())


def prior_history(targets: pd.DataFrame, population: pd.DataFrame, aliases: Aliases,
                  pseudo_trials: float, buffer_days: int = 1) -> pd.DataFrame:
    """Sponsor history for each target trial, point in time.

    `targets`: nct_id, study_first_submitted_date, lead_sponsor_name.
    `population`: nct_id, study_first_submitted_date, lead_sponsor_name, overall_status,
    completion_date, primary_completion_date.
    `buffer_days`: a prior trial counts as resolved only when it resolved at least this
    many days before the target's registration (resolution date <= registration date -
    buffer_days). The registry can show a new status weeks after the actual completion
    date, so feature v2 uses 90: resolved 89 days before registration doesn't count, 90
    does. The default, 1, is feature v1's rule (strictly before the registration date).
    The pooled rate uses the same cutoff. `sponsor_prior_registered` has no buffer: a
    registration is public from its date.
    Returns one row per target (index nct_id): sponsor_key, the three features, and
    `pooled_rate` (kept for checking; not a feature).
    """
    if buffer_days < 1:
        raise ValueError("buffer_days must be at least 1: a trial resolving on the registration date never counts")
    pop = population.copy()
    pop["key"] = pop["lead_sponsor_name"].map(aliases.key)
    pop["reg"] = pd.to_datetime(pop["study_first_submitted_date"])
    pop["known"] = resolution_dates(pop)
    pop["terminated"] = pop["overall_status"].astype(object).map(canonical_status).map(RESOLVED)

    res = pop.dropna(subset=["known"]).sort_values("known")
    pooled_known = res["known"].to_numpy()
    pooled_term = np.concatenate([[0], np.cumsum(res["terminated"].to_numpy(dtype=float))])

    t = targets.copy()
    t["key"] = t["lead_sponsor_name"].map(aliases.key)
    t["reg"] = pd.to_datetime(t["study_first_submitted_date"])
    reg_arr = t["reg"].to_numpy()
    # Latest resolution date that still counts for each target: r - buffer_days, inclusive.
    cutoff_arr = (t["reg"] - pd.Timedelta(days=buffer_days)).to_numpy()

    # Pooled rate at each target's date: resolved and terminated counts up to the cutoff.
    n_pooled = np.searchsorted(pooled_known, cutoff_arr, side="right")
    pooled_rate = pooled_term[n_pooled] / np.maximum(n_pooled, 1)
    pooled_rate[n_pooled == 0] = np.nan

    registered = np.zeros(len(t), dtype=np.int64)
    resolved = np.zeros(len(t), dtype=np.int64)
    terminated = np.zeros(len(t), dtype=float)
    pop_by_key = {k: g for k, g in pop.groupby("key")}
    res_by_key = {k: g for k, g in res.groupby("key")}
    for key, rows in t.groupby("key").indices.items():
        r = reg_arr[rows]
        if key in pop_by_key:
            regs = np.sort(pop_by_key[key]["reg"].to_numpy())
            registered[rows] = np.searchsorted(regs, r, side="left")
        if key in res_by_key:
            g = res_by_key[key]  # already sorted by `known`
            n = np.searchsorted(g["known"].to_numpy(), cutoff_arr[rows], side="right")
            cum = np.concatenate([[0], np.cumsum(g["terminated"].to_numpy(dtype=float))])
            resolved[rows] = n
            terminated[rows] = cum[n]

    # Before any trial in the population resolved there is no pooled rate to shrink toward;
    # the raw share is used then (NaN with no history at all). The cohort starts in 2008,
    # years after the population's first resolutions, so this guards fixtures only.
    with np.errstate(invalid="ignore", divide="ignore"):
        shrunk = (terminated + pseudo_trials * pooled_rate) / (resolved + pseudo_trials)
        raw = terminated / resolved
    rate = np.where(np.isnan(pooled_rate), raw, shrunk)
    return pd.DataFrame({
        "sponsor_key": t["key"].astype("string").to_numpy(),
        "sponsor_prior_registered": pd.array(registered, dtype="Int64"),
        "sponsor_prior_resolved": pd.array(resolved, dtype="Int64"),
        "sponsor_prior_termination_rate": pd.array(rate, dtype="Float64"),
        "pooled_rate": pd.array(pooled_rate, dtype="Float64"),
    }, index=pd.Index(t["nct_id"], name="nct_id")).sort_index()


def population(candidates: pd.DataFrame, cohort: CohortConfig) -> pd.DataFrame:
    """The prior-trial population: the cohort filter on latest-record values, with no registration window.

    `candidates` are `aact.cohort_candidates` rows (every trial in the snapshot).
    """
    unbounded = dataclasses.replace(cohort, registered_on_or_after=date(1900, 1, 1), registered_before=None)
    return filter_cohort(candidates, unbounded)

"""Field drift on 2019 registrations: how often does a field change between the archive view and the latest record?

Usage:
    uv run python -m trial_termination_risk.archives.drift

For each drift_dev trial in the archive view, builds one value per candidate RQ1 field
from two views of the same trial:

- **archive**: the archive view (`view.py`), its record shortly after first posting;
- **latest**: the pinned 2026-11-01 snapshot, read through the same extraction code
  (`extract.extract_table`), so both views have the same columns and canonical forms.

and reports, per field, the share of trials whose value differs, split into value to
value, NULL to value (filled in later) and value to NULL. Numeric fields add the size of
changes (median ratio latest/archive for enrollment and counts, day shifts for dates).
Outcome counts (primary and secondary, archive view v3) are compared as numbers; only
the outcome type of each row is read. Eligibility criteria are compared by hash and length only: the text is hashed in memory,
never stored or printed. Three hashes: the raw text, the text with whitespace collapsed,
and its content (lower-case letters and digits only). The third exists because the
registry re-formatted every record's criteria after 2019 (old archives mark line breaks
with `~` and bullets with `-`; current records use `*` bullets and backslash escapes),
so the first two differ for every trial whether or not the criteria changed. Results go to `docs/drift_2019.md` (aggregate numbers only).

The drift table decides which fields count as stable for the honest model (fields
that rarely change after registration can be read from the latest record of training
trials), and whether the cohort filter's latest-record fields (study type, phase, lead
sponsor class) are safe. Thresholds are proposed from these numbers, not set here.

Held-out rule. Drift is computed on drift_dev (2019 registrations, no modeling band)
only. `drift_dev_ids` is the single entry point for choosing trials, and it refuses any
other role. Lead sponsor class is compared on the coarse four-class grouping, because
old archives have four classes against nine now. Therapeutic area comes from the
latest-record MeSH terms in both views, so it is not in the table. Status is an outcome,
not a field, so it is not compared.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from trial_termination_risk.archives.catalog import md
from trial_termination_risk.archives.extract import TABLE_COLUMNS, extract_table
from trial_termination_risk.archives.view import load_archive_view
from trial_termination_risk.data.cohort import CohortConfig, load_cohort_config
from trial_termination_risk.data.split import load_split
from trial_termination_risk.paths import DOCS_DIR, aact_dir

DRIFT_ROLE = "drift_dev"
# The coarse lead-sponsor grouping the 2017 archives use; the later classes split OTHER.
COARSE_SPONSOR = {"INDUSTRY": "INDUSTRY", "NIH": "NIH", "FED": "FED"}
# Candidate stable-field thresholds shown in the report (share of trials whose value changes).
CANDIDATE_THRESHOLDS = (0.02, 0.05, 0.10)
# Date shifts above this many days count as a material move (past month-only rounding).
MATERIAL_SHIFT_DAYS = 31
# Numeric changes above this relative size count as material.
MATERIAL_RATIO = 0.10


def drift_dev_ids(coverage: pd.DataFrame) -> list[str]:
    """Trials drift may use: drift_dev, present in the archive view. Nothing else gets through."""
    rows = coverage.loc[(coverage["role"] == DRIFT_ROLE) & (coverage["status"] == "extracted"), "nct_id"]
    return sorted(rows)


def _restrict(tables: dict[str, pd.DataFrame], ids: list[str]) -> dict[str, pd.DataFrame]:
    wanted = set(ids)
    return {t: df[df["nct_id"].isin(wanted)] for t, df in tables.items()}


def coarse_class(cls: object) -> str | None:
    """Agency class on the four-class grouping: INDUSTRY, NIH, FED, OTHER."""
    if cls is None or cls is pd.NA or (isinstance(cls, float) and np.isnan(cls)):
        return None
    return COARSE_SPONSOR.get(str(cls), "OTHER")


def _set_text(values: pd.Series) -> str:
    """A set of categorical values as one sorted text ('' for none)."""
    return "|".join(sorted(set(values.dropna().astype(str))))


_WS = re.compile(r"\s+")
_NOT_ALNUM = re.compile(r"[^0-9a-z]")


def _missing(text: object) -> bool:
    return text is None or text is pd.NA or (isinstance(text, float) and np.isnan(text))


def text_content(text: str) -> str:
    """Lower-case letters and digits only: what is left when layout and markup are removed."""
    return _NOT_ALNUM.sub("", text.lower())


def _hash(text: object, level: str) -> str | None:
    """SHA-256 of the text at one level: `raw`, `whitespace` (collapsed) or `content`."""
    if _missing(text):
        return None
    s = str(text)
    if level == "whitespace":
        s = _WS.sub(" ", s).strip()
    elif level == "content":
        s = text_content(s)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Field:
    """One compared field: its name, kind (category, number, date, text_hash) and group."""

    name: str
    kind: str
    group: str


FIELDS: tuple[Field, ...] = (
    Field("study_type", "category", "cohort filter"),
    Field("phase", "category", "cohort filter"),
    Field("lead_sponsor_class_coarse", "category", "cohort filter"),
    Field("collaborator_classes_coarse", "category", "sponsor"),
    Field("allocation", "category", "design"),
    Field("masking", "category", "design"),
    Field("intervention_model", "category", "design"),
    Field("primary_purpose", "category", "design"),
    Field("intervention_types", "category", "design"),
    Field("number_of_arms", "number", "design"),
    Field("enrollment", "number", "enrollment"),
    Field("enrollment_type", "category", "enrollment"),
    Field("start_date", "date", "dates"),
    Field("start_date_type", "category", "dates"),
    Field("primary_completion_date", "date", "dates"),
    Field("primary_completion_date_type", "category", "dates"),
    Field("completion_date", "date", "dates"),
    Field("completion_date_type", "category", "dates"),
    Field("number_of_sites", "number", "sites"),
    Field("number_of_countries", "number", "sites"),
    Field("minimum_age", "category", "eligibility"),
    Field("maximum_age", "category", "eligibility"),
    Field("gender", "category", "eligibility"),
    Field("healthy_volunteers", "category", "eligibility"),
    Field("has_dmc", "category", "oversight"),
    Field("is_fda_regulated_drug", "category", "oversight"),
    Field("is_fda_regulated_device", "category", "oversight"),
    Field("primary_outcome_count", "number", "outcomes"),
    Field("secondary_outcome_count", "number", "outcomes"),
    Field("criteria_text", "text_hash", "eligibility"),
    Field("criteria_text_normalized", "text_hash", "eligibility"),
    Field("criteria_text_content", "text_hash", "eligibility"),
)
FIELD_NAMES = tuple(f.name for f in FIELDS)
# The length compared beside each text hash: characters for the raw and whitespace
# levels, letters and digits for the content level.
TEXT_LENGTH = {"criteria_text": "criteria_length", "criteria_text_normalized": "criteria_length",
               "criteria_text_content": "criteria_content_length"}


def outcome_counts(tables: dict[str, pd.DataFrame], idx: pd.Index) -> tuple[pd.Series, pd.Series]:
    """Number of primary and of secondary outcome rows per trial (0 when the record lists none).

    Only `outcome_type` is read; the extraction keeps nothing else from `design_outcomes`.
    "other" (pre-specified other) outcomes are not counted. A trial with no rows gets 0
    here, as for sites and countries; the feature group keeps that case apart.
    """
    o = tables["design_outcomes"]
    kind = o["outcome_type"].astype("string")
    counts = [o[(kind == k).fillna(False)].groupby("nct_id").size().reindex(idx).fillna(0).astype("Int64")
              for k in ("primary", "secondary")]
    return counts[0], counts[1]


def trial_fields(tables: dict[str, pd.DataFrame], ids: list[str]) -> pd.DataFrame:
    """One row per trial in `ids`, one column per compared field, from one view's tables.

    Trials missing from a child table get the value for "none" (no collaborators, no
    interventions, zero sites or countries), since an absent row means the record lists
    none. Criteria text is replaced by three hashes (raw, whitespace-collapsed, content)
    and two lengths; the text itself is dropped here.
    """
    idx = pd.Index(sorted(ids), name="nct_id")
    out = pd.DataFrame(index=idx)
    s = tables["studies"].drop_duplicates("nct_id").set_index("nct_id").reindex(idx)
    for c in ("study_type", "phase", "number_of_arms", "enrollment", "enrollment_type", "start_date",
              "start_date_type", "primary_completion_date", "primary_completion_date_type", "completion_date",
              "completion_date_type", "has_dmc", "is_fda_regulated_drug", "is_fda_regulated_device"):
        out[c] = s[c]

    sp = tables["sponsors"].copy()
    sp["coarse"] = sp["agency_class"].map(coarse_class)
    lead = sp[sp["lead_or_collaborator"] == "lead"].drop_duplicates("nct_id").set_index("nct_id")["coarse"]
    out["lead_sponsor_class_coarse"] = lead.reindex(idx)
    collab = sp[sp["lead_or_collaborator"] == "collaborator"].groupby("nct_id")["coarse"].agg(_set_text)
    out["collaborator_classes_coarse"] = collab.reindex(idx).fillna("")

    d = tables["designs"].drop_duplicates("nct_id").set_index("nct_id").reindex(idx)
    for c in ("allocation", "masking", "intervention_model", "primary_purpose"):
        out[c] = d[c]
    iv = tables["interventions"].groupby("nct_id")["intervention_type"].agg(_set_text)
    out["intervention_types"] = iv.reindex(idx).fillna("")

    out["number_of_sites"] = tables["facilities"].groupby("nct_id").size().reindex(idx).fillna(0).astype("Int64")
    co = tables["countries"]
    out["number_of_countries"] = (co[co["removed"] != "t"].groupby("nct_id")["name"].nunique()
                                  .reindex(idx).fillna(0).astype("Int64"))

    out["primary_outcome_count"], out["secondary_outcome_count"] = outcome_counts(tables, idx)

    e = tables["eligibilities"].drop_duplicates("nct_id").set_index("nct_id").reindex(idx)
    for c in ("minimum_age", "maximum_age", "gender", "healthy_volunteers"):
        out[c] = e[c]
    crit = e["criteria"]
    out["criteria_text"] = [_hash(t, "raw") for t in crit]
    out["criteria_text_normalized"] = [_hash(t, "whitespace") for t in crit]
    out["criteria_text_content"] = [_hash(t, "content") for t in crit]
    out["criteria_length"] = crit.astype("string").str.len().astype("Int64")
    out["criteria_content_length"] = pd.array(
        [None if _missing(t) else len(text_content(str(t))) for t in crit], dtype="Int64")
    return out


def _null(s: pd.Series) -> pd.Series:
    return s.isna() | (s.astype("string") == "")


def compare_field(a: pd.Series, b: pd.Series, kind: str) -> dict:
    """Change statistics for one field: archive values `a`, latest values `b` (same index).

    Empty text counts as NULL for the transition split (an empty set of collaborators is
    "none", and none to some is a fill-in, not a value change).
    """
    na, nb = _null(a), _null(b)
    if kind == "date":
        same = (a == b).fillna(False) | (na & nb)
    elif kind == "number":
        same = (a.astype("Float64") == b.astype("Float64")).fillna(False) | (na & nb)
    else:
        same = (a.astype("string") == b.astype("string")).fillna(False) | (na & nb)
    n = len(a)
    changed = ~same
    out = {
        "trials": n,
        "changed": int(changed.sum()),
        "changed_share": float(changed.mean()) if n else float("nan"),
        "value_to_value": int((changed & ~na & ~nb).sum()),
        "null_to_value": int((changed & na & ~nb).sum()),
        "value_to_null": int((changed & ~na & nb).sum()),
        "archive_null_share": float(na.mean()) if n else float("nan"),
        "latest_null_share": float(nb.mean()) if n else float("nan"),
    }
    both = changed & ~na & ~nb
    if kind == "number" and both.any():
        x, y = a[both].astype(float), b[both].astype(float)
        ratio = (y / x).replace([np.inf, -np.inf], np.nan)
        out["median_ratio_latest_to_archive"] = float(ratio.median())
        out["p10_ratio"] = float(ratio.quantile(0.1))
        out["p90_ratio"] = float(ratio.quantile(0.9))
        rel = ((y - x).abs() / x.abs()).replace([np.inf, -np.inf], np.nan)
        out["material_share"] = float(((rel > MATERIAL_RATIO) | (x == 0)).sum() / n)
    if kind == "date" and both.any():
        shift = (pd.to_datetime(b[both]) - pd.to_datetime(a[both])).dt.days
        out["median_shift_days"] = float(shift.median())
        out["median_abs_shift_days"] = float(shift.abs().median())
        out["p90_abs_shift_days"] = float(shift.abs().quantile(0.9))
        out["material_share"] = float((shift.abs() > MATERIAL_SHIFT_DAYS).sum() / n)
    if kind == "date":
        # The same comparison at month precision: a month-only date that later gets its
        # day (2019-03-31 -> 2019-03-12) does not count as a change here.
        ym_a = pd.to_datetime(a).dt.to_period("M").astype("string")
        ym_b = pd.to_datetime(b).dt.to_period("M").astype("string")
        month_changed = ((ym_a != ym_b).fillna(True) & ~na & ~nb) | (na ^ nb)
        out["changed_share_month_precision"] = float(month_changed.mean()) if n else float("nan")
    return out


def top_transitions(a: pd.Series, b: pd.Series, k: int = 4) -> str:
    """The most common archive -> latest changes of a categorical field, with counts."""
    changed = ~((a.astype("string") == b.astype("string")).fillna(False) | (_null(a) & _null(b)))
    if not changed.any():
        return ""
    pairs = pd.DataFrame({"a": a[changed].astype("string").replace("", "(none)").fillna("(null)"),
                          "b": b[changed].astype("string").replace("", "(none)").fillna("(null)")})
    counts = pairs.value_counts().head(k)
    return "; ".join(f"{x} -> {y} ({n})" for (x, y), n in counts.items())


def drift_table(archive: pd.DataFrame, latest: pd.DataFrame, subset: pd.Index | None = None) -> pd.DataFrame:
    """Per-field change statistics, archive against latest, over the trials in `subset`."""
    idx = archive.index if subset is None else subset
    rows = []
    for f in FIELDS:
        a, b = archive.loc[idx, f.name], latest.loc[idx, f.name]
        row = {"field": f.name, "group": f.group, "kind": f.kind, **compare_field(a, b, f.kind)}
        if f.kind == "category":
            row["top_changes (archive -> latest)"] = top_transitions(a, b)
        if f.kind == "text_hash":
            length = TEXT_LENGTH[f.name]
            la, lb = archive.loc[idx, length], latest.loc[idx, length]
            ch = (a != b).fillna(False) & a.notna() & b.notna()
            if ch.any():
                x, y = la[ch].astype(float), lb[ch].astype(float)
                row["median_ratio_latest_to_archive"] = float((y / x).median())
                row["median_abs_length_change"] = float((y - x).abs().median())
        rows.append(row)
    return pd.DataFrame(rows).set_index("field")


def stable_sets(table: pd.DataFrame, thresholds=CANDIDATE_THRESHOLDS) -> dict[float, list[str]]:
    """Fields whose changed share is below each candidate threshold."""
    return {t: [f for f, s in table["changed_share"].items() if s < t] for t in thresholds}


def cohort_filter_check(archive: pd.DataFrame, latest: pd.DataFrame, cohort: CohortConfig) -> pd.DataFrame:
    """How many trials would fail the cohort filter on their archive values, by filter field.

    drift_dev trials pass the filter on latest-record values (that is how they entered
    the cohort), so this counts the trials the filter would have kept out at
    registration. Sponsor class is read on the coarse grouping, where INDUSTRY means the
    same in both views. The reverse direction (trials that passed at registration and
    left the filter later) cannot be measured from cohort trials alone.
    """
    tests = {
        "study_type": cohort.study_types,
        "phase": cohort.phases,
        "lead_sponsor_class_coarse": frozenset(coarse_class(c) for c in cohort.lead_sponsor_classes),
    }
    rows = {}
    any_fail = pd.Series(False, index=archive.index)
    for field, allowed in tests.items():
        fail_a = ~archive[field].isin(allowed)
        fail_b = ~latest[field].isin(allowed)
        any_fail |= fail_a
        rows[field] = {"fail_on_archive": int(fail_a.sum()), "fail_on_latest": int(fail_b.sum()),
                       "fail_on_archive_share": float(fail_a.mean())}
    rows["any of the three"] = {"fail_on_archive": int(any_fail.sum()), "fail_on_latest": 0,
                                "fail_on_archive_share": float(any_fail.mean())}
    out = pd.DataFrame(rows).T
    return out.astype({"fail_on_archive": int, "fail_on_latest": int, "fail_on_archive_share": float})


def latest_tables(snapshot: str, ids: list[str],
                  reader: Callable[[duckdb.DuckDBPyConnection, object, str, str], tuple] = extract_table
                  ) -> dict[str, pd.DataFrame]:
    """The drift_dev trials' rows from the pinned snapshot, in the archive view's layout."""
    folder = aact_dir(snapshot)
    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(ids))}))
    return {t: reader(con, folder, t, snapshot)[0] for t in TABLE_COLUMNS}


def _fmt(table: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ("group", "trials", "changed", "changed_share", "value_to_value", "null_to_value",
                        "value_to_null", "archive_null_share", "latest_null_share") if c in table]
    return table[keep]


def report(table: pd.DataFrame, table_nodelay: pd.DataFrame, n_all: int, n_nodelay: int, snapshot: str,
           filter_check: pd.DataFrame | None = None) -> str:
    sets = stable_sets(table)
    numeric_cols = [c for c in ("median_ratio_latest_to_archive", "p10_ratio", "p90_ratio", "median_shift_days",
                                "median_abs_shift_days", "p90_abs_shift_days", "material_share",
                                "changed_share_month_precision", "median_abs_length_change") if c in table]
    sized = table.loc[table["kind"].isin(["number", "date", "text_hash"]), numeric_cols]
    cats = table.loc[table["kind"] == "category", ["top_changes (archive -> latest)"]]
    side = pd.DataFrame({"changed_share (all)": table["changed_share"],
                         "changed_share (not delayed)": table_nodelay["changed_share"]})
    ranked = table.sort_values("changed_share")[["group", "changed_share", "null_to_value", "value_to_value"]]
    lines = [
        "# Field drift on 2019 registrations (generated)\n",
        ("Generated by `trial_termination_risk.archives.drift`; do not edit by hand. Exploratory. Trials: "
         f"drift_dev (registered 2019) in the archive view, n = {n_all} ({n_nodelay} without the delayed-posting "
         f"flag). Each field is compared between the archive view (first archive after first posting) and the "
         f"latest record (pinned snapshot {snapshot}), after mapping both to the same canonical forms. "
         "Aggregate numbers only; eligibility text is compared by hash and length, never stored. No held-out "
         "trial is used.\n"),
        ("`changed_share` counts any difference, including a value filled in later (`null_to_value`). Empty sets "
         "(no collaborators, no interventions) count as NULL in that split. Lead sponsor class is on the coarse "
         "grouping (INDUSTRY, NIH, FED, OTHER). Sites are facility rows; countries exclude removed ones. "
         "Criteria text is compared at three levels: raw, whitespace collapsed, and content (lower-case letters "
         "and digits only). The registry re-formatted all criteria text after 2019 (line-break and bullet "
         "markup), so only the content level separates real edits from formatting.\n"),
        "## Change by field\n\n" + md(_fmt(table), ".3f") + "\n",
        "## Size of changes (numeric, date and text fields; trials with a value in both views)\n\n"
        + ("Ratios are latest / archive. `material_share` is the share of all trials with a change over "
           f"{int(MATERIAL_RATIO * 100)}% (numbers) or over {MATERIAL_SHIFT_DAYS} days (dates).\n\n")
        + md(sized, ".3f") + "\n",
        "## Most common changes (categorical fields)\n\n" + md(cats) + "\n",
        ("## Cohort filter on archive values\n\nEvery drift_dev trial passes the cohort filter on its latest "
         "record. Trials that would fail it on the archive record (the filter as it would have been applied at "
         "registration):\n\n" + md(filter_check, ".3f") + "\n") if filter_check is not None else "",
        "## Delayed posting\n\nChanged share with and without trials flagged `delayed_posting` (proposed threshold).\n\n"
        + md(side, ".3f") + "\n",
        "## Fields ranked by changed share\n\n" + md(ranked, ".3f") + "\n",
        "## Stable set under candidate thresholds (changed share below the threshold)\n",
    ]
    for t, fields in sets.items():
        lines.append(f"- below {t:.0%}: {', '.join(fields) or 'none'}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Field drift between the archive view and the latest record (drift_dev).")
    parser.add_argument("--snapshot", help="pinned snapshot date (default: the split's)")
    args = parser.parse_args()
    snapshot = args.snapshot or load_split().snapshot_date
    tables, cov = load_archive_view()
    ids = drift_dev_ids(cov)
    if not ids:
        raise SystemExit("no drift_dev trials in the archive view; extract their archives first")
    archive = trial_fields(_restrict(tables, ids), ids)
    latest = trial_fields(latest_tables(snapshot, ids), ids)
    delayed = cov.set_index("nct_id").loc[ids, "delayed_posting"].fillna(False).astype(bool)
    nodelay = pd.Index([i for i in ids if not delayed[i]], name="nct_id")
    table = drift_table(archive, latest)
    table_nodelay = drift_table(archive, latest, nodelay)
    check = cohort_filter_check(archive, latest, load_cohort_config())
    text = report(table, table_nodelay, len(ids), len(nodelay), snapshot, check)
    dest = DOCS_DIR / "drift_2019.md"
    dest.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()

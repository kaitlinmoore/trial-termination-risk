"""Descriptive checks on the feature tables (train, validation and drift_dev only).

Usage:
    uv run python -m trial_termination_risk.features.checks

Writes `docs/feature_checks.md` (aggregate numbers only):

1. Coverage: rows per role in each table, and held-out flag coverage (how many trials
   have each flag computed; never how many are flagged).
2. Missing values per feature by role, latest view (train, validation, drift_dev), and
   archive view (drift_dev).
3. On drift_dev, per feature, the share of trials whose value differs between views.
4. The honest set's record features against `docs/drift_2019.md`: each should differ
   for under 5% of drift_dev trials, close to the drift field it was measured as.
   (Sponsor history, also in honest, is identical across views by construction.)
5. Outcome counts (feature v2): missing rates by role and view, view difference on
   drift_dev against the drift report, and whether each is under the 5% stable limit.
6. Criteria counts are format-independent: on drift_dev trials whose criteria content
   hash is unchanged between views, how often each count agrees.
7. Sponsor-name normalization: raw names, rule-normalized names and keys over the
   prior-trial population, and the share of trials covered by curated aliases. How much
   history development trials have, and, when the v1 table is on disk, how the 90-day
   resolution buffer changed that.

Held-out rule. `dev_rows` is the only way rows reach a statistic here, and it refuses
held-out. Held-out appears only in row and coverage counts. No statistic uses a label.
"""

from __future__ import annotations

import pandas as pd

from trial_termination_risk.archives.catalog import md
from trial_termination_risk.archives.drift import _hash, latest_tables
from trial_termination_risk.archives.view import load_archive_view
from trial_termination_risk.data import aact
from trial_termination_risk.data.cohort import load_cohort_config
from trial_termination_risk.data.cohort_table import load_cohort_table
from trial_termination_risk.data.split import load_split
from trial_termination_risk.features import flags as flag_mod
from trial_termination_risk.features.build import (
    archive_path,
    flags_name,
    latest_path,
    table_path,
)
from trial_termination_risk.features.criteria import criteria_counts
from trial_termination_risk.features.dictionary import (
    MISSING_LEVEL,
    V1_PATH,
    Dictionary,
    load_dictionary,
)
from trial_termination_risk.features.sponsor_history import (
    load_aliases,
    normalize_name,
    population,
)
from trial_termination_risk.paths import DOCS_DIR

DEV_ROLES = ("train", "validation", "drift_dev")
HONEST_LIMIT = 0.05
OUTCOME_COLUMNS = ("primary_outcome_count", "secondary_outcome_count")
COUNT_COLUMNS = ("criteria_inclusion_count", "criteria_exclusion_count", "criteria_unsectioned_count",
                 "criteria_content_length")


def dev_rows(table: pd.DataFrame, roles: pd.Series, wanted: tuple[str, ...]) -> pd.DataFrame:
    """Rows of `table` whose role is in `wanted`; refuses held-out."""
    if "heldout" in wanted or not set(wanted) <= set(DEV_ROLES):
        raise ValueError("feature checks read train, validation and drift_dev only")
    r = table["nct_id"].map(roles)
    return table.loc[r.isin(wanted)].assign(role=r[r.isin(wanted)])


def missing_share(rows: pd.DataFrame, d: Dictionary) -> pd.Series:
    """Per feature: share MISSING (categories) or null (numbers); multi-hot: share with no value set."""
    out = {}
    for f in d.features:
        if f.type == "category":
            out[f.name] = float((rows[f.name] == MISSING_LEVEL).mean())
        elif f.type in ("integer", "float"):
            out[f.name] = float(rows[f.name].isna().mean())
        elif f.type == "multi_hot":
            out[f"{f.name} (none listed)"] = float((~rows[list(f.columns)].any(axis=1)).mean())
    return pd.Series(out)


def view_difference(latest: pd.DataFrame, archive: pd.DataFrame, d: Dictionary) -> pd.DataFrame:
    """Per feature, share of trials (same ids, both views) whose value differs; multi-hot as a whole."""
    a = archive.set_index("nct_id")
    b = latest.set_index("nct_id").loc[a.index]
    rows = []
    for f in d.features:
        cols = list(f.columns)
        x, y = a[cols].astype(object), b[cols].astype(object)
        same = ((x == y) | (x.isna() & y.isna())).all(axis=1)
        rows.append({"feature": f.name, "source": f.source, "stable_field": f.stable_field or "-",
                     "honest": "honest" in f.sets, "differs_share": float((~same).mean())})
    return pd.DataFrame(rows).set_index("feature")


def drift_report_shares(path=DOCS_DIR / "drift_2019.md") -> dict[str, float]:
    """changed_share per field from the committed drift report's "Change by field" table."""
    text = path.read_text(encoding="utf-8")
    section = text.split("## Change by field", 1)[1].split("\n## ", 1)[0]
    rows = [line.strip("|").split("|") for line in section.splitlines() if line.startswith("| ")]
    header = [c.strip() for c in rows[0]]
    col = header.index("changed_share")
    return {r[0].strip(): float(r[col]) for r in rows[1:]}


def honest_comparison(diff: pd.DataFrame, shares: dict[str, float]) -> pd.DataFrame:
    """Honest-set record features: view difference here against the drift field's share in drift_2019.md.

    Features with no drift field (sponsor history, point in time) are left out: they are
    identical across views by construction, and the pair contract checks that.
    """
    h = diff[diff["honest"] & (diff["stable_field"] != "-")].copy()
    h["drift_2019_share"] = h["stable_field"].map(shares)
    h["under_5pct"] = h["differs_share"] < HONEST_LIMIT
    return h[["stable_field", "differs_share", "drift_2019_share", "under_5pct"]]


def criteria_agreement(arch_crit: pd.Series, latest_crit: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Agreement of each count between views, on trials whose content hash is unchanged (and overall)."""
    ids = arch_crit.index.intersection(latest_crit.index)
    a, b = arch_crit.loc[ids], latest_crit.loc[ids]
    ha = pd.Series([_hash(t, "content") for t in a], index=ids)
    hb = pd.Series([_hash(t, "content") for t in b], index=ids)
    unchanged = (ha == hb) & ha.notna()
    ca, cb = criteria_counts(a), criteria_counts(b)
    rows = {}
    for c in COUNT_COLUMNS:
        agree = (ca[c] == cb[c]).fillna(ca[c].isna() & cb[c].isna())
        rows[c] = {"agree, content unchanged": float(agree[unchanged].mean()),
                   "agree, all trials": float(agree.mean())}
    all_three = ((ca[list(COUNT_COLUMNS[:3])] == cb[list(COUNT_COLUMNS[:3])]).all(axis=1))
    rows["all three item counts"] = {"agree, content unchanged": float(all_three[unchanged].mean()),
                                     "agree, all trials": float(all_three.mean())}
    return pd.DataFrame(rows).T, {"trials": len(ids), "content_unchanged": int(unchanged.sum())}


def sponsor_summary(snapshot: str) -> pd.DataFrame:
    """Name counts over the prior-trial population: raw, normalized by rule, after aliases."""
    con = aact.connect(aact.snapshot_path(snapshot), tables=["studies", "sponsors"])
    pop = population(aact.cohort_candidates(con), load_cohort_config())
    aliases = load_aliases()
    norm = pop["lead_sponsor_name"].map(normalize_name)
    keys = pop["lead_sponsor_name"].map(aliases.key)
    kc = keys.value_counts()
    values = {
        "population trials": f"{len(pop):,}",
        "distinct raw names": f"{pop['lead_sponsor_name'].nunique():,}",
        "distinct after rules": f"{norm.nunique():,}",
        "distinct sponsor keys (after aliases)": f"{keys.nunique():,}",
        "alias rows": f"{len(aliases.mapping)}",
        "trials whose key comes from an alias": f"{int((norm != keys).sum()):,}",
        "share of trials in the 100 largest keys": f"{kc.head(100).sum() / len(pop):.3f}",
        "keys with a single trial": f"{int((kc == 1).sum()):,}",
    }
    return pd.DataFrame({"value": values}).rename_axis("measure")


def history_summary(latest: pd.DataFrame, roles: pd.Series, earlier: pd.DataFrame | None = None,
                    earlier_label: str = "v1") -> pd.DataFrame:
    """Sponsor-history coverage on development roles: how much history trials have (no labels).

    With `earlier` (an earlier version's latest table), adds that version's median prior
    resolved and share with no prior resolved, to show the effect of a rule change.
    """
    rows = dev_rows(latest, roles, DEV_ROLES)
    g = rows.groupby("role")
    out = pd.DataFrame({
        "trials": g.size(),
        "median prior registered": g["sponsor_prior_registered"].median(),
        "share with no prior registered": g["sponsor_prior_registered"].apply(lambda s: float((s == 0).mean())),
        "median prior resolved": g["sponsor_prior_resolved"].median(),
        "share with no prior resolved": g["sponsor_prior_resolved"].apply(lambda s: float((s == 0).mean())),
    })
    if earlier is not None:
        e = dev_rows(earlier, roles, DEV_ROLES).groupby("role")["sponsor_prior_resolved"]
        out[f"median prior resolved ({earlier_label})"] = e.median()
        out[f"share with no prior resolved ({earlier_label})"] = e.apply(lambda s: float((s == 0).mean()))
    return out.reindex(list(DEV_ROLES))


def outcome_summary(lat_dev: pd.DataFrame, arc_dev: pd.DataFrame) -> pd.DataFrame:
    """Outcome counts by role and view: share with no outcomes listed, null shares, medians (no labels)."""
    views = {**{f"{r} (latest)": lat_dev[lat_dev["role"] == r] for r in DEV_ROLES}, "drift_dev (archive)": arc_dev}
    out = {}
    for label, rows in views.items():
        out[label] = {"trials": len(rows), "share no outcomes listed": float(rows["outcomes_none_listed"].mean()),
                      **{f"median {c}": float(rows[c].median()) for c in OUTCOME_COLUMNS}}
    table = pd.DataFrame(out).T
    return table.astype({"trials": int})


def outcome_drift(diff: pd.DataFrame, shares: dict[str, float]) -> pd.DataFrame:
    """Outcome counts on drift_dev: view difference of the feature, the drift report's share, the 5% limit."""
    rows = {c: {"differs_share": diff.loc[c, "differs_share"], "drift_2019_share": shares.get(c, float("nan")),
                "under_5pct": bool(diff.loc[c, "differs_share"] < HONEST_LIMIT)} for c in OUTCOME_COLUMNS}
    return pd.DataFrame(rows).T


def report(d: Dictionary, snapshot: str) -> str:
    cohort = load_cohort_table(snapshot)
    roles = cohort.set_index("nct_id")["role"]
    latest = pd.read_parquet(latest_path(d))
    archive = pd.read_parquet(archive_path(d))
    flags = pd.read_parquet(table_path(flags_name(d)))

    rows = pd.DataFrame({"latest": latest["nct_id"].map(roles).value_counts(),
                         "archive": archive["nct_id"].map(roles).value_counts()}).fillna(0).astype(int)
    rows.index.name = "role"

    lat_dev = dev_rows(latest, roles, DEV_ROLES)
    arc_dev = dev_rows(archive, roles, ("drift_dev",))
    miss = pd.DataFrame({r: missing_share(lat_dev[lat_dev["role"] == r], d) for r in DEV_ROLES})
    miss["drift_dev (archive)"] = missing_share(arc_dev, d)
    miss.index.name = "feature"

    lat_drift = lat_dev[lat_dev["role"] == "drift_dev"]
    diff = view_difference(lat_drift, arc_dev, d)
    shares = drift_report_shares()
    honest = honest_comparison(diff, shares)
    outcomes = outcome_summary(lat_dev, arc_dev)
    outcome_diff = outcome_drift(diff, shares)
    v1_path = latest_path(load_dictionary(V1_PATH))
    earlier = pd.read_parquet(v1_path) if v1_path.exists() and d.version != "features_v1" else None
    honest_any = float(_any_differs(lat_drift, arc_dev, d.feature_columns("honest")))

    drift_ids = list(arc_dev["nct_id"])
    arch_tables, _ = load_archive_view()
    arch_crit = arch_tables["eligibilities"].drop_duplicates("nct_id").set_index("nct_id")["criteria"]
    arch_crit = arch_crit.loc[arch_crit.index.isin(drift_ids)]
    lat_crit = latest_tables(snapshot, drift_ids)["eligibilities"].drop_duplicates("nct_id").set_index(
        "nct_id")["criteria"]
    agree, n = criteria_agreement(arch_crit, lat_crit)
    agree.index.name = "count"
    splits = flag_mod.drift_dev_splits(flags).rename_axis("drift_dev flag")

    return "\n".join([
        "# Feature checks (generated)\n",
        ("Generated by `trial_termination_risk.features.checks`; do not edit by hand. Exploratory. Feature "
         f"dictionary {d.version}, snapshot {snapshot}. Statistics use train, validation and drift_dev rows "
         "only; held-out trials appear only in row and coverage counts. No statistic uses a label. "
         "Aggregate numbers only.\n"),
        "## Coverage\n\nRows per role in each feature table:\n\n" + md(rows) + "\n",
        (f"Held-out flags (`{flags_name(d)}`): trials with each flag computed. Flagged counts are given for "
         "drift_dev only.\n\n" + md(flag_mod.coverage_counts(flags)) + "\n\n"
         + md(splits) + "\n"),
        ("## Missing values by role\n\nShare MISSING (categories) or null (numbers); for multi-hot features, "
         "the share of trials with no value listed. Indicator columns are not listed: they are never null.\n\n"
         + md(miss, ".3f") + "\n"),
        (f"## View difference on drift_dev\n\nn = {len(arc_dev)} drift_dev trials in both tables. Share of "
         "trials whose value differs between the archive and the latest view (a multi-hot feature differs "
         "when any of its columns does). `latest_always` and `point_in_time` features are identical by "
         "construction.\n\n" + md(diff, ".3f") + "\n"),
        (f"## Honest set against the drift report\n\nEach honest-set feature against the drift field it was "
         f"measured as (`docs/drift_2019.md`). Limit {HONEST_LIMIT:.0%}. Share of drift_dev trials with any "
         f"honest-set column differing: {honest_any:.3f}.\n\n" + md(honest, ".3f") + "\n"),
        ("## Outcome counts\n\nNumber of primary and of secondary outcomes (`design_outcomes` rows by type; "
         "measure text is never read). Both counts are null when a record lists no outcomes of any type "
         "(`outcomes_none_listed`). By role and view:\n\n" + md(outcomes, ".3f") + "\n\n"
         "View difference on drift_dev against the drift report (which counts a record with no outcomes as 0, so "
         f"the two shares can differ slightly), and the {HONEST_LIMIT:.0%} stable limit. Joining `honest` needs "
         "the stable-set config to change first; that is a proposal, not applied here.\n\n"
         + md(outcome_diff, ".3f") + "\n"),
        (f"## Criteria counts across formats\n\ndrift_dev trials with criteria text in both views: {n['trials']}; "
         f"content hash unchanged (letters and digits identical): {n['content_unchanged']}. Share of trials "
         "where each count agrees between the archive layout and the latest layout. On unchanged content a "
         "format-independent count should agree; the rest is what the counting rules still miss (headings "
         "written as list items, sub-lists).\n\n" + md(agree, ".3f") + "\n"),
        ("## Sponsor-name normalization\n\nOver the prior-trial population (industry Phase 2/3 interventional "
         "trials in the snapshot, any registration date):\n\n" + md(sponsor_summary(snapshot)) + "\n\n"
         "How much history the development roles' trials have (feature values only, no labels). A prior trial "
         "counts as resolved only once it resolved at least "
         f"{d.raw['sponsor_history'].get('resolution_buffer_days', 1)} days before registration"
         + ("; the `(v1)` columns are the v1 table's values (resolved strictly before registration)"
            if earlier is not None else "") + ":\n\n"
         + md(history_summary(latest, roles, earlier), ".3f") + "\n"),
    ])


def _any_differs(latest: pd.DataFrame, archive: pd.DataFrame, cols: list[str]) -> float:
    a = archive.set_index("nct_id")[cols].astype(object)
    b = latest.set_index("nct_id").loc[a.index, cols].astype(object)
    same = ((a == b) | (a.isna() & b.isna())).all(axis=1)
    return float((~same).mean())


def main() -> None:
    snapshot = load_split().snapshot_date
    text = report(load_dictionary(), snapshot)
    dest = DOCS_DIR / "feature_checks.md"
    dest.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()

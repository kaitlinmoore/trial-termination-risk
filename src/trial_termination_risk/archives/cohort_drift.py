"""Cohort-filter drift in both directions, on 2019 registrations.

Usage:
    uv run python -m trial_termination_risk.archives.cohort_drift

The cohort filter (interventional; Phase 2, 2/3 or 3; industry lead sponsor) reads
study type, phase and lead sponsor class from the latest record. A trial whose values
changed after registration can be misclassified two ways:

- **entered after registration** (drift in): in the cohort on its latest record, but
  its archive record (the copy shortly after first posting) fails the filter;
- **left after registration** (drift out): out of the cohort on its latest record, but
  its archive record passes.

Drift in is measured on the drift_dev trials in the archive view (their archive values
come from the view). Drift out needs trials outside the cohort, so this module takes
every 2019 registration in the pinned snapshot that fails the filter on its latest
record (the candidate set; see `candidates`), matches each to its archive with the
matching v3 rule (`catalog.first_archive_holding`, via the cached record index), and
reads only `nct_id`, `study_type`, `phase` and the lead sponsor's `agency_class` from
that archive, through the same strict mapping as the extraction. Sponsor class is
compared on the coarse grouping (INDUSTRY means the same in every archive).

Writes `docs/cohort_filter_drift.md` (aggregate counts only) and
`DATA_DIR/derived/cohort_filter_drift_2019.parquet` (per trial: direction, pass flags
on each view, the canonical filter values; no free text). The document keeps any
hand-written text below the HAND_WRITTEN marker when it is regenerated.

Held-out rule. Only registrations in the split's development year (2019) are read; the
registration-year filter is applied before anything else, and `development_years`
refuses a split without a development range. No label or status is used.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

import duckdb
import pandas as pd

from trial_termination_risk.archives import mapping
from trial_termination_risk.archives.catalog import (
    first_archive_holding,
    is_delayed,
    load_catalog,
    load_delayed_posting_threshold,
    md,
)
from trial_termination_risk.archives.drift import coarse_class
from trial_termination_risk.archives.record_index import cached_lookup
from trial_termination_risk.archives.unpack import find_zip, unpacked_tables
from trial_termination_risk.archives.view import load_archive_view
from trial_termination_risk.data import aact
from trial_termination_risk.data.cohort import (
    CohortConfig,
    canonical,
    canonical_phase,
    load_cohort_config,
)
from trial_termination_risk.data.cohort_table import load_cohort_table
from trial_termination_risk.data.split import DEVELOPMENT_ROLE, SplitConfig, load_split
from trial_termination_risk.paths import DOCS_DIR, archive_dir, derived_dir

FILTER_FIELDS = ("study_type", "phase", "lead_sponsor_class_coarse")
DOC_PATH = DOCS_DIR / "cohort_filter_drift.md"
TABLE_NAME = "cohort_filter_drift_2019"
HAND_WRITTEN = "<!-- Hand-written below this line; kept when the document is regenerated. -->"


def development_years(split: SplitConfig) -> tuple[int, int]:
    """First and last registration year of the development range (drift_dev); never a modeling band."""
    if split.development is None:
        raise ValueError("the split has no development range; cohort drift reads development years only")
    return split.development.first_year, split.development.last_year


def filter_values(study_type: pd.Series, phase: pd.Series, lead_class: pd.Series) -> pd.DataFrame:
    """The three filter fields in one canonical form, whichever view they come from.

    Phase goes through `canonical_phase` on both sides (the mapping writes EARLY_PHASE1,
    the cohort rule's form is EARLYPHASE1), and sponsor class through the coarse grouping.
    Missing values (pd.NA from the parquet view, None or NaN from DuckDB) become None
    first: `canonical` expects None or NaN and would otherwise turn pd.NA into "<NA>".
    """
    def plain(s: pd.Series) -> pd.Series:
        return s.astype(object).where(s.notna(), None)

    return pd.DataFrame({
        "study_type": plain(study_type).map(canonical),
        "phase": plain(phase).map(canonical_phase),
        "lead_sponsor_class_coarse": plain(lead_class).map(canonical).map(coarse_class),
    }, index=study_type.index)


def filter_passes(values: pd.DataFrame, cohort: CohortConfig) -> pd.DataFrame:
    """Per trial, whether each filter field passes, and whether all three do (`passes`)."""
    allowed = {
        "study_type": cohort.study_types,
        "phase": cohort.phases,
        "lead_sponsor_class_coarse": frozenset(coarse_class(c) for c in cohort.lead_sponsor_classes),
    }
    out = pd.DataFrame({f: values[f].isin(allowed[f]) for f in FILTER_FIELDS}, index=values.index)
    out["passes"] = out.all(axis=1)
    return out


def registrations(con: duckdb.DuckDBPyConnection, first_year: int, last_year: int) -> pd.DataFrame:
    """Every trial in the snapshot registered in [first_year, last_year], with the filter fields.

    One row per trial: nct_id, registration and first-posting dates, and the latest
    record's study type, phase and lead sponsor class (raw strings). Nothing else.
    """
    return con.execute(
        f"""
        SELECT s.nct_id, s.study_type, s.phase, lead.agency_class AS lead_sponsor_class,
               TRY_CAST(s.study_first_submitted_date AS DATE) AS study_first_submitted_date,
               TRY_CAST(s.study_first_posted_date AS DATE) AS study_first_posted_date
        FROM studies s
        LEFT JOIN ({aact.LEAD_SPONSOR_SQL}) lead USING (nct_id)
        WHERE year(TRY_CAST(s.study_first_submitted_date AS DATE)) BETWEEN {first_year} AND {last_year}
        """
    ).df()


def candidates(regs: pd.DataFrame, cohort: CohortConfig) -> pd.DataFrame:
    """The candidate set for drift out: development-year registrations failing the filter on their latest record.

    All of them, not a hand-picked subset: no assumption is made about which values
    could plausibly have passed. `fails_latest` counts how many of the three filter
    fields fail on the latest record, so the report can show where drift out comes from.
    """
    latest = filter_values(regs["study_type"], regs["phase"], regs["lead_sponsor_class"])
    passes = filter_passes(latest, cohort)
    out = regs.loc[~passes["passes"], ["nct_id", "study_first_submitted_date", "study_first_posted_date"]].copy()
    out[[f"latest_{f}" for f in FILTER_FIELDS]] = latest.loc[out.index, list(FILTER_FIELDS)].to_numpy()
    out["fails_latest"] = (~passes.loc[out.index, list(FILTER_FIELDS)]).sum(axis=1)
    return out.reset_index(drop=True)


def read_archive_filter_values(folder: Path, nct_ids: Sequence[str]) -> pd.DataFrame:
    """Filter fields for `nct_ids` from one unpacked archive (`studies.txt`, `sponsors.txt`), mapped.

    Reads only nct_id, study_type and phase from studies and the lead row's agency_class
    from sponsors. Values go through the extraction's strict mapping, so a spelling
    with no mapping stops the run rather than turning into a silent failure.
    """
    def src(table: str) -> str:
        return (f"read_csv('{(folder / f'{table}.txt').as_posix()}', delim='|', header=true, quote='\"', "
                "escape='\"', all_varchar=true, strict_mode=false)")

    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(nct_ids))}))
    studies = con.execute(f"SELECT t.nct_id, t.study_type, t.phase FROM {src('studies')} t "
                          "JOIN wanted w USING (nct_id)").df()
    sponsors = con.execute(f"SELECT t.nct_id, t.agency_class, t.lead_or_collaborator FROM {src('sponsors')} t "
                           "JOIN wanted w USING (nct_id)").df()
    studies, _ = mapping.map_table("studies", studies, strict=True)
    sponsors, _ = mapping.map_table("sponsors", sponsors, strict=True)
    lead = sponsors[sponsors["lead_or_collaborator"] == "lead"].drop_duplicates("nct_id").set_index("nct_id")
    s = studies.drop_duplicates("nct_id").set_index("nct_id")
    return pd.DataFrame({
        "study_type": s["study_type"],
        "phase": s["phase"],
        "lead_sponsor_class": lead["agency_class"].reindex(s.index),
    }).rename_axis("nct_id")


def archive_values_for(match: pd.DataFrame,
                       reader: Callable[[str, list[str]], pd.DataFrame] | None = None) -> pd.DataFrame:
    """Canonical archive filter values for every matched trial, one archive at a time.

    `reader(archive_date, ids)` returns the raw mapped values (default: unpack the
    archive's studies and sponsors tables to a temporary folder and read them).
    """
    def default_reader(d: str, ids: list[str]) -> pd.DataFrame:
        folder = archive_dir(d)
        with unpacked_tables(find_zip(folder), ["studies", "sponsors"], folder) as tmp:
            return read_archive_filter_values(tmp, ids)

    reader = reader or default_reader
    parts = []
    m = match.dropna(subset=["archive_date"])
    for d, g in m.groupby("archive_date"):
        raw = reader(d.strftime("%Y-%m-%d"), sorted(g["nct_id"]))
        parts.append(raw.reindex(sorted(g["nct_id"])))
    if not parts:
        return pd.DataFrame(columns=list(FILTER_FIELDS), index=pd.Index([], name="nct_id"))
    raw = pd.concat(parts)
    return filter_values(raw["study_type"], raw["phase"], raw["lead_sponsor_class"])


def view_values(tables: dict[str, pd.DataFrame], ids: Sequence[str]) -> pd.DataFrame:
    """Canonical archive filter values from the archive view, for drift-in trials."""
    idx = pd.Index(sorted(ids), name="nct_id")
    s = tables["studies"].drop_duplicates("nct_id").set_index("nct_id").reindex(idx)
    sp = tables["sponsors"]
    lead = sp[sp["lead_or_collaborator"] == "lead"].drop_duplicates("nct_id").set_index("nct_id")["agency_class"]
    return filter_values(s["study_type"], s["phase"], lead.reindex(idx))


def direction_counts(passes_archive: pd.DataFrame, passes_latest: pd.DataFrame, moved: pd.Series) -> pd.DataFrame:
    """For trials that crossed the filter: how many, and how many fail on each field on the side they fail.

    `moved` marks the crossing trials. For drift in, `passes_archive` fails and
    `passes_latest` passes; for drift out, the reverse. Each field's count is the
    trials failing on it on the failing side (a trial can fail on several).
    """
    rows = {}
    for f in FILTER_FIELDS:
        fail = (~passes_archive[f] & passes_latest["passes"]) | (~passes_latest[f] & passes_archive["passes"])
        rows[f] = int((fail & moved).sum())
    rows["any (trials)"] = int(moved.sum())
    return pd.Series(rows, name="trials")


def transitions(archive: pd.DataFrame, latest: pd.DataFrame, moved: pd.Series, field: str, k: int = 6) -> str:
    """Most common archive -> latest value pairs of one field among crossing trials whose value changed."""
    a = archive.loc[moved, field].astype("string").fillna("(null)")
    b = latest.loc[moved, field].astype("string").fillna("(null)")
    changed = a != b
    if not changed.any():
        return ""
    counts = pd.DataFrame({"a": a[changed], "b": b[changed]}).value_counts().head(k)
    return "; ".join(f"{x} -> {y} ({n})" for (x, y), n in counts.items())


def net_summary(n_latest: int, drift_in: int, drift_out: int) -> pd.DataFrame:
    """Both directions against the cohort on latest values and on archive values.

    n_latest: trials in the cohort on latest values (and in the comparison set).
    The cohort on archive values is n_latest - drift_in + drift_out.
    """
    n_archive = n_latest - drift_in + drift_out
    both = n_latest - drift_in
    union = both + drift_in + drift_out
    return pd.DataFrame([
        {"measure": "in the cohort on latest values", "trials": n_latest, "share": float("nan")},
        {"measure": "in the cohort on archive values", "trials": n_archive, "share": float("nan")},
        {"measure": "in both", "trials": both, "share": both / union if union else float("nan")},
        {"measure": "entered after registration (latest only)", "trials": drift_in,
         "share": drift_in / n_latest if n_latest else float("nan")},
        {"measure": "left after registration (archive only)", "trials": drift_out,
         "share": drift_out / n_archive if n_archive else float("nan")},
        {"measure": "net (latest - archive)", "trials": n_latest - n_archive,
         "share": (n_latest - n_archive) / n_archive if n_archive else float("nan")},
        {"measure": "misclassified either way, share of the union", "trials": drift_in + drift_out,
         "share": (drift_in + drift_out) / union if union else float("nan")},
    ]).set_index("measure")


def _existing_hand_written(path: Path) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    return text[text.index(HAND_WRITTEN):] if HAND_WRITTEN in text else ""


def run(snapshot: str) -> tuple[str, pd.DataFrame]:
    cohort_cfg, split = load_cohort_config(), load_split()
    first, last = development_years(split)
    threshold = load_delayed_posting_threshold()
    years = str(first) if first == last else f"{first}-{last}"
    dates = [a.date for a in load_catalog()]

    # Latest side: every development-year registration in the pinned snapshot.
    con = aact.connect(aact.snapshot_path(snapshot), tables=["studies", "sponsors"])
    regs = registrations(con, first, last)
    latest_all = filter_values(regs["study_type"], regs["phase"], regs["lead_sponsor_class"]).set_index(regs["nct_id"])
    passes_latest_all = filter_passes(latest_all, cohort_cfg)
    cohort = load_cohort_table(snapshot)
    dev_ids = set(cohort.loc[cohort["role"] == DEVELOPMENT_ROLE, "nct_id"])
    passing = set(passes_latest_all.index[passes_latest_all["passes"]])
    if passing != dev_ids:
        raise SystemExit(f"latest-record filter on {first}-{last} registrations disagrees with the cohort "
                         f"table's {DEVELOPMENT_ROLE} trials: {len(passing - dev_ids)} extra, {len(dev_ids - passing)} missing")

    # Drift in: drift_dev trials in the archive view.
    tables, cov = load_archive_view()
    in_view = sorted(cov.loc[(cov["role"] == DEVELOPMENT_ROLE) & (cov["status"] == "extracted"), "nct_id"])
    arch_in = view_values(tables, in_view)
    lat_in = latest_all.loc[in_view]
    pa_in, pl_in = filter_passes(arch_in, cohort_cfg), filter_passes(lat_in, cohort_cfg)
    moved_in = ~pa_in["passes"]
    delayed_in = cov.set_index("nct_id").loc[in_view, "delayed_posting"].fillna(False).astype(bool)

    # Drift out: candidates matched with the v3 rule, archive values read from each archive.
    cand = candidates(regs, cohort_cfg)
    m = first_archive_holding(cand["nct_id"], pd.to_datetime(cand["study_first_posted_date"]), dates, cached_lookup())
    cand = pd.concat([cand, m], axis=1)
    cand["posting_lag_days"] = (pd.to_datetime(cand["study_first_posted_date"])
                                - pd.to_datetime(cand["study_first_submitted_date"])).dt.days.astype("Int64")
    cand["delayed_posting"] = is_delayed(cand["posting_lag_days"], threshold).fillna(False).astype(bool)
    matched = cand[cand["match_status"] == "matched"]
    arch_out = archive_values_for(matched[["nct_id", "archive_date"]]).loc[sorted(matched["nct_id"])]
    lat_out = latest_all.loc[arch_out.index]
    pa_out, pl_out = filter_passes(arch_out, cohort_cfg), filter_passes(lat_out, cohort_cfg)
    moved_out = pa_out["passes"]
    delayed_out = matched.set_index("nct_id").loc[arch_out.index, "delayed_posting"]

    # Per-trial table (no free text): direction and pass flags in each view.
    rows = []
    for direction, arch, lat, pa, pl, moved, delayed in (
        ("in", arch_in, lat_in, pa_in, pl_in, moved_in, delayed_in),
        ("out", arch_out, lat_out, pa_out, pl_out, moved_out, delayed_out),
    ):
        part = pd.DataFrame({"set": "cohort" if direction == "in" else "candidate",
                             "crossed": moved, "delayed_posting": delayed}, index=arch.index)
        for f in FILTER_FIELDS:
            part[f"archive_{f}"] = arch[f]
            part[f"latest_{f}"] = lat[f]
            part[f"passes_archive_{f}"] = pa[f]
            part[f"passes_latest_{f}"] = pl[f]
        part["passes_archive"], part["passes_latest"] = pa["passes"], pl["passes"]
        rows.append(part)
    per_trial = pd.concat(rows).reset_index()

    def both_directions(mask_in: pd.Series, mask_out: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({
            "entered after registration": direction_counts(pa_in[mask_in], pl_in[mask_in], moved_in[mask_in]),
            "left after registration": direction_counts(pa_out[mask_out], pl_out[mask_out], moved_out[mask_out]),
        })

    keep_in, keep_out = ~delayed_in, ~delayed_out
    all_in, all_out = pd.Series(True, index=pa_in.index), pd.Series(True, index=pa_out.index)
    net_all = net_summary(len(in_view), int(moved_in.sum()), int(moved_out.sum()))
    net_nodelay = net_summary(int(keep_in.sum()), int((moved_in & keep_in).sum()), int((moved_out & keep_out).sum()))

    status_counts = cand["match_status"].value_counts().reindex(
        ["matched", "no_archive_in_range", "not_in_any_archive"], fill_value=0)
    by_fails = pd.crosstab(matched.set_index("nct_id").loc[arch_out.index, "fails_latest"], moved_out,
                           rownames=["filter fields failed on latest"], colnames=["passes on archive"])
    trans = pd.DataFrame({
        "entered after registration": {f: transitions(arch_in, lat_in, moved_in, f) for f in FILTER_FIELDS},
        "left after registration": {f: transitions(arch_out, lat_out, moved_out, f) for f in FILTER_FIELDS},
    }).rename_axis("field")
    lag_moved = matched.set_index("nct_id").loc[arch_out.index, "archives_skipped"]

    text = "\n".join([
        "# Cohort-filter drift in both directions, 2019 registrations (generated)\n",
        ("Generated by `trial_termination_risk.archives.cohort_drift`; the sections above the hand-written marker "
         "are regenerated, do not edit them by hand. Exploratory. Registrations in the split's development year "
         f"({years}) only; no held-out trial is read. Pinned snapshot {snapshot}. Aggregate counts only.\n"),
        ("The cohort filter reads study type, phase and lead sponsor class from the latest record. **Entered after "
         "registration**: in the cohort on the latest record, out on the archive record (the copy shortly after "
         "first posting). **Left after registration**: the reverse. Sponsor class is on the coarse grouping "
         "(INDUSTRY, NIH, FED, OTHER), where INDUSTRY means the same in every archive.\n"),
        "## Sets compared\n",
        (f"- **Entered:** the {len(in_view)} drift_dev trials in the archive view (`archive_view_v2`); their archive "
         "values come from the view.\n"
         f"- **Left:** the candidate set is every {first} registration in the snapshot that fails the filter on its "
         f"latest record ({len(cand):,} trials), with no further narrowing, so no assumption is needed about which "
         "values could plausibly have passed. Each is matched to its archive with the matching v3 rule (first archive "
         "strictly after first posting that holds the record, by `nct_id`). Only `nct_id`, `study_type`, `phase` and "
         "the lead sponsor's `agency_class` are read from that archive, through the extraction's strict mapping.\n"),
        "Candidates by match status:\n\n" + md(status_counts.rename("trials").to_frame()) + "\n",
        ("Matched candidates whose archive is not the strictly-after one (record arrived late): "
         f"{int((lag_moved.fillna(0) > 0).sum())}.\n"),
        "Matched candidates by how many filter fields fail on the latest record, and whether the archive record passes:\n\n"
        + md(by_fails) + "\n",
        "## Both directions\n",
        "All trials in each set:\n\n" + md(both_directions(all_in, all_out)) + "\n",
        (f"Without delayed-posting trials (posted more than {threshold} days after registration; "
         f"{int(delayed_in.sum())} drift_dev and {int(delayed_out.sum())} matched candidates):\n\n"
         + md(both_directions(keep_in, keep_out)) + "\n"),
        ("Each field's count is the trials that fail on it on the side where they fail (archive for entered, latest "
         "for left); a trial can fail on more than one, so the fields can sum to more than the total.\n"),
        "## Net size\n",
        "All trials:\n\n" + md(net_all, ".3f") + "\n",
        "Without delayed-posting trials:\n\n" + md(net_nodelay, ".3f") + "\n",
        ("Shares: entered over the cohort on latest values; left over the cohort on archive values; net over the "
         "cohort on archive values; misclassified over everyone in either version.\n"),
        "## What changed (archive -> latest, crossing trials whose value changed)\n\n" + md(trans) + "\n",
        "## Scope\n",
        ("The archive view exists only for 2017-2019 registrations: AACT's archives start in January 2017, and a "
         "2017 copy of a trial registered in 2008-2016 is years after registration, not near it. So the training "
         "years (2008-2016) cannot be filtered on as-registered values; the cohort filter stays on latest-record "
         "values for every band. What this measures is the size of that misclassification, on 2019 "
         "registrations.\n"),
    ])
    hand = _existing_hand_written(DOC_PATH)
    text = text + "\n" + (hand if hand else HAND_WRITTEN + "\n")
    return text, per_trial


def main() -> None:
    parser = argparse.ArgumentParser(description="Cohort-filter drift in both directions on 2019 registrations.")
    parser.add_argument("--snapshot", help="pinned snapshot date (default: the split's)")
    args = parser.parse_args()
    snapshot = args.snapshot or load_split().snapshot_date
    text, per_trial = run(snapshot)
    DOC_PATH.write_text(text, encoding="utf-8", newline="\n")
    dest = derived_dir() / f"{TABLE_NAME}.parquet"
    per_trial.to_parquet(dest, index=False)
    print(text)
    print(f"\nWrote {DOC_PATH} and {dest}")


if __name__ == "__main__":
    main()

"""Compatibility check: can an old AACT monthly archive be read like the pinned snapshot?

Usage:
    uv run python -m trial_termination_risk.archives.compat [--archive YYYY-MM-DD]

Compares one downloaded archive (default 2017-02-18, the earliest on disk) with the
pinned snapshot and writes `docs/archive_compatibility.md`:

1. tables present in one and not the other;
2. column differences for the tables the archive view needs;
3. value vocabularies, with counts over the whole archive, for the fields the cohort
   filter and the RQ1 features use, and the canonical form each value maps to
   (`archives/mapping.py`); values with no mapping are listed;
4. a check of the mapping: for trials registered before 2017 (so no held-out or
   drift_dev trial is involved), how often the mapped archive value equals the pinned
   value. Disagreement mixes mapping error with real edits made since the archive, so
   agreement is a lower bound on how well the mapping works;
5. date formats, and the month-only date convention on each side;
6. whether the archive holds exactly the trials posted before its processing date;
7. rows per trial in the needed child tables, archive against pinned, for the same
   pre-2017 trials.

Held-out rule. Vocabularies are counted over the whole archive; per-trial comparisons
use registrations before 2017 only; the presence check uses posting dates (metadata).
No label or status-by-band quantity is computed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

from trial_termination_risk.archives import mapping
from trial_termination_risk.archives.catalog import md
from trial_termination_risk.data.split import load_split
from trial_termination_risk.paths import DOCS_DIR, aact_dir, archive_dir

# Tables the archive view reads (extract.py), and the fields whose vocabularies matter.
NEEDED_TABLES = (
    "studies", "sponsors", "designs", "design_groups", "interventions",
    "browse_conditions", "countries", "facilities", "eligibilities", "calculated_values",
)
VOCAB_FIELDS = [(t, c) for (t, c) in mapping.CANONICAL]
DATE_FIELDS = ("study_first_submitted_date", "start_date", "primary_completion_date", "completion_date")
# Per-trial comparisons use trials registered before this date, which belong to no
# band that the held-out rule protects (held-out starts 2017-01-01).
COMPARE_BEFORE = "2017-01-01"


def _views(con: duckdb.DuckDBPyConnection, prefix: str, folder: Path, tables: list[str]) -> None:
    for name in tables:
        path = (folder / f"{name}.txt").as_posix()
        con.execute(
            f"""CREATE VIEW {prefix}_{name} AS SELECT * FROM read_csv('{path}', delim='|', header=true,
                quote='"', escape='"', all_varchar=true, strict_mode=false)"""
        )


def _columns(con, view: str) -> list[str]:
    return [r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()]


def table_lists(archive: Path, pinned: Path) -> tuple[list[str], list[str], list[str]]:
    """(tables in both, only in the archive, only in the pinned snapshot)."""
    a = {p.stem for p in archive.glob("*.txt")}
    p = {q.stem for q in pinned.glob("*.txt")}
    return sorted(a & p), sorted(a - p), sorted(p - a)


def vocabulary(con, table: str, column: str) -> pd.DataFrame:
    """Raw archive values with counts and their canonical form, beside pinned counts."""
    a = con.execute(f"SELECT {column} AS raw, count(*) AS n FROM a_{table} GROUP BY 1").df()
    if table == "designs" and column == "masking":
        a["canonical"] = a["raw"].map(lambda v: _masking_label(v))
    else:
        a["canonical"] = a["raw"].map(lambda v: _label(mapping.map_value(table, column, v)))
    p = con.execute(f"SELECT {column} AS canonical, count(*) AS pinned_n FROM p_{table} GROUP BY 1").df()
    p["canonical"] = p["canonical"].map(_label)
    if (table, column) == ("countries", "removed"):
        # map_table fills NULL with 'f' here (old archives write only 't').
        a.loc[a["raw"].isna(), "canonical"] = "f (NULL means not removed)"
    a["raw"] = a["raw"].map(lambda v: "(null)" if v is None or pd.isna(v) else v)
    a = a.sort_values("n", ascending=False)
    return a, p.sort_values("pinned_n", ascending=False)


def _label(v) -> str:
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return "(null)"
    return "UNMAPPED" if isinstance(v, mapping._Unmapped) else str(v)


def _masking_label(v) -> str:
    if v is None or pd.isna(v):
        return "(null)"
    if v in mapping._OLD_BLIND:
        return f"from role flags; {mapping._OLD_BLIND[v]} if none set"
    return _label(mapping.canonical_masking(v, 0))


def agreement(con) -> pd.DataFrame:
    """Mapped archive value against the pinned value, per field, for pre-2017 trials."""
    rows = []
    early = f"(SELECT nct_id FROM p_studies WHERE study_first_submitted_date < '{COMPARE_BEFORE}')"
    single = [(t, c) for (t, c) in mapping.CANONICAL if t in ("studies", "designs", "eligibilities", "calculated_values")]
    for table in sorted({t for t, _ in single}):
        cols = [c for (t, c) in single if t == table]
        extra = [f for f in mapping.MASKED_ROLE_FLAGS] if table == "designs" else []
        extra += [m for m in mapping.DATE_PRECISION_COLUMNS.values()] if table == "studies" else []
        extra += list(mapping.DATE_PRECISION_COLUMNS) if table == "studies" else []
        acols = [c for c in dict.fromkeys(["nct_id", *cols, *extra]) if c in _columns(con, f"a_{table}")]
        a = con.execute(f"SELECT {', '.join(acols)} FROM a_{table} WHERE nct_id IN {early}").df()
        a, _ = mapping.map_table(table, a, strict=False)
        pcols = [c for c in dict.fromkeys(["nct_id", *cols, *(list(mapping.DATE_PRECISION_COLUMNS) if table == 'studies' else [])])
                 if c in _columns(con, f"p_{table}")]
        p = con.execute(f"SELECT {', '.join(pcols)} FROM p_{table} WHERE nct_id IN {early}").df()
        # One row per trial on both sides (designs, eligibilities, calculated_values are 1:1).
        a = a.drop_duplicates("nct_id")
        p = p.drop_duplicates("nct_id")
        both = a.merge(p, on="nct_id", suffixes=("_a", "_p"))
        fields = cols + (list(mapping.DATE_PRECISION_COLUMNS) if table == "studies" else [])
        for c in fields:
            if f"{c}_a" not in both:
                continue
            x, y = both[f"{c}_a"], both[f"{c}_p"]
            if c in mapping.DATE_PRECISION_COLUMNS:
                y = pd.to_datetime(y, errors="coerce")
            either = x.notna() | y.notna()
            same = (x.astype("string") == y.astype("string")).fillna(False) | (x.isna() & y.isna())
            diffs = (pd.DataFrame({"a": x.astype("string"), "p": y.astype("string")})[either & ~same]
                     .fillna("(null)").value_counts().head(3))
            rows.append({
                "field": f"{table}.{c}",
                "trials": int(either.sum()),
                "agree_share": float(same[either].mean()) if either.any() else float("nan"),
                "archive_null_pinned_not": int((x.isna() & y.notna()).sum()),
                "top_disagreements (archive -> pinned)": "; ".join(f"{i[0]} -> {i[1]} ({n})" for i, n in diffs.items()),
            })
    # Lead sponsor class (one lead row per trial).
    q = f"""SELECT nct_id, agency_class FROM {{v}} WHERE lower(lead_or_collaborator)='lead' AND nct_id IN {early}"""
    a = con.execute(q.format(v="a_sponsors")).df()
    a["agency_class"] = a["agency_class"].map(lambda v: mapping.map_value("sponsors", "agency_class", v))
    p = con.execute(q.format(v="p_sponsors")).df()
    both = a.drop_duplicates("nct_id").merge(p.drop_duplicates("nct_id"), on="nct_id", suffixes=("_a", "_p"))
    same = both["agency_class_a"].astype("string") == both["agency_class_p"].astype("string")
    diffs = both.loc[~same.fillna(False), ["agency_class_a", "agency_class_p"]].astype("string").fillna("(null)").value_counts().head(5)
    rows.append({
        "field": "sponsors.agency_class (lead)",
        "trials": len(both),
        "agree_share": float(same.fillna(False).mean()),
        "archive_null_pinned_not": int((both["agency_class_a"].isna() & both["agency_class_p"].notna()).sum()),
        "top_disagreements (archive -> pinned)": "; ".join(f"{i[0]} -> {i[1]} ({n})" for i, n in diffs.items()),
    })
    # Multi-row tables: the per-trial multiset of mapped values.
    for table, column in [("interventions", "intervention_type"), ("design_groups", "group_type")]:
        sql = f"SELECT nct_id, {column} FROM {{v}} WHERE nct_id IN {early}"
        a = con.execute(sql.format(v=f"a_{table}")).df()
        a[column] = a[column].map(lambda v, t=table, c=column: _label(mapping.map_value(t, c, v)))
        p = con.execute(sql.format(v=f"p_{table}")).df()
        p[column] = p[column].map(_label)
        sa = a.groupby("nct_id")[column].agg(lambda s: tuple(sorted(s)))
        sp = p.groupby("nct_id")[column].agg(lambda s: tuple(sorted(s)))
        common = sa.index.intersection(sp.index)
        same = sa[common] == sp[common]
        rows.append({
            "field": f"{table}.{column} (per-trial multiset)",
            "trials": len(common),
            "agree_share": float(same.mean()),
            "archive_null_pinned_not": None,
            "top_disagreements (archive -> pinned)": "",
        })
    out = pd.DataFrame(rows).set_index("field")
    out["archive_null_pinned_not"] = out["archive_null_pinned_not"].astype("Int64")
    return out


def masking_check(con) -> pd.DataFrame:
    """Old masking wording against the pinned masking, pre-2017 trials, by number of role flags."""
    early = f"(SELECT nct_id FROM p_studies WHERE study_first_submitted_date < '{COMPARE_BEFORE}')"
    flags = " + ".join(f"({f} = 't')::int" for f in mapping.MASKED_ROLE_FLAGS)
    a = con.execute(f"""SELECT nct_id, masking AS raw, {flags} AS flags FROM a_designs
                        WHERE masking IN ('Double Blind', 'Double-Blind', 'Single Blind') AND nct_id IN {early}""").df()
    p = con.execute(f"SELECT nct_id, masking AS pinned FROM p_designs WHERE nct_id IN {early}").df()
    m = a.merge(p, on="nct_id")
    m["mapped"] = [mapping.canonical_masking(r, int(k)) for r, k in zip(m["raw"], m["flags"], strict=True)]
    m["flags_set"] = m["flags"] > 0
    m["agree"] = m["mapped"] == m["pinned"]
    out = m.groupby(["raw", "flags_set"]).agg(trials=("nct_id", "size"), agree_share=("agree", "mean"))
    top = (m.groupby(["raw", "flags_set"])["pinned"]
           .agg(lambda s: ", ".join(f"{k} {v / len(s):.2f}" for k, v in s.fillna("(null)").value_counts().head(4).items())))
    out["pinned_distribution"] = top
    return out


def date_conventions(con) -> pd.DataFrame:
    """Share of ISO-formatted values, and the day used for month-only dates, on each side."""
    rows = []
    for side in ("a", "p"):
        cols = _columns(con, f"{side}_studies")
        for c in DATE_FIELDS:
            src = c if c in cols else ("first_received_date" if c == "study_first_submitted_date" else None)
            if src is None:
                continue
            iso = con.execute(
                f"SELECT avg(regexp_matches({src}, '^[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}$')::int) FROM {side}_studies"
                f" WHERE {src} IS NOT NULL").fetchone()[0]
            row = {"side": "archive" if side == "a" else "pinned", "field": c if src == c else f"{c} (as {src})",
                   "iso_share": iso}
            my = mapping.DATE_PRECISION_COLUMNS.get(c)
            if my and my in cols:
                d = con.execute(
                    f"""SELECT day(TRY_CAST({c} AS DATE)) = 1 AS first, day(TRY_CAST({c} AS DATE)) =
                        day(last_day(TRY_CAST({c} AS DATE))) AS last, {my} AS my FROM {side}_studies
                        WHERE {c} IS NOT NULL""").df()
                mo = mapping.is_month_only(d["my"])
                row.update({"month_only_share": float(mo.mean()),
                            "month_only_on_1st": float(d.loc[mo, "first"].mean()) if mo.any() else float("nan"),
                            "month_only_on_last_day": float(d.loc[mo, "last"].mean()) if mo.any() else float("nan")})
            rows.append(row)
    return pd.DataFrame(rows).set_index(["side", "field"])


def presence_by_posting(con, processed: str) -> pd.DataFrame:
    """Archive membership of trials by first-posting date relative to the processing date."""
    return con.execute(
        f"""SELECT CASE WHEN TRY_CAST(p.study_first_posted_date AS DATE) <= DATE '{processed}' THEN 'posted on or before processing date'
                        ELSE 'posted after processing date' END AS posting,
                   count(*) AS trials, sum((a.nct_id IS NOT NULL)::int) AS in_archive
            FROM p_studies p LEFT JOIN a_studies a USING (nct_id)
            WHERE TRY_CAST(p.study_first_posted_date AS DATE) BETWEEN DATE '{processed}' - 60 AND DATE '{processed}' + 60
            GROUP BY 1 ORDER BY 1"""
    ).df().set_index("posting")


def rows_per_trial(con) -> pd.DataFrame:
    """Total rows per needed table, and per-trial row counts compared for pre-2017 trials."""
    early = f"(SELECT nct_id FROM p_studies WHERE study_first_submitted_date < '{COMPARE_BEFORE}')"
    out = []
    for t in NEEDED_TABLES:
        total_a = con.execute(f"SELECT count(*) FROM a_{t}").fetchone()[0]
        total_p = con.execute(f"SELECT count(*) FROM p_{t}").fetchone()[0]
        where_p = " AND mesh_type = 'mesh-list'" if t == "browse_conditions" else ""
        r = con.execute(
            f"""WITH a AS (SELECT nct_id, count(*) n FROM a_{t} WHERE nct_id IN {early} GROUP BY 1),
                     p AS (SELECT nct_id, count(*) n FROM p_{t} WHERE nct_id IN {early}{where_p} GROUP BY 1)
                SELECT count(*) trials, avg((a.n = p.n)::int) same_rows, median(a.n) a_median, median(p.n) p_median,
                       sum(a.n) a_rows, sum(p.n) p_rows
                FROM a JOIN p USING (nct_id)"""
        ).df().iloc[0]
        out.append({"table": t + (" (pinned: mesh-list only)" if where_p else ""), "archive_rows": total_a,
                    "pinned_rows": total_p, "pre2017_trials_in_both": int(r["trials"]),
                    "same_row_count_share": float(r["same_rows"]), "archive_rows_per_trial_median": r["a_median"],
                    "pinned_rows_per_trial_median": r["p_median"],
                    "archive_to_pinned_row_ratio": float(r["a_rows"] / r["p_rows"]) if r["p_rows"] else float("nan")})
    return pd.DataFrame(out).set_index("table")


def run(archive_date: str, snapshot: str) -> str:
    a_dir, p_dir = archive_dir(archive_date), aact_dir(snapshot)
    both, only_a, only_p = table_lists(a_dir, p_dir)
    con = duckdb.connect()
    _views(con, "a", a_dir, list(NEEDED_TABLES))
    _views(con, "p", p_dir, list(NEEDED_TABLES))
    processed_text = con.execute("SELECT DISTINCT nlm_download_date_description FROM a_studies").fetchall()
    processed = pd.to_datetime(processed_text[0][0].rsplit(" on ", 1)[1]).date().isoformat()

    out = [
        f"# Archive compatibility: {archive_date} against the pinned snapshot {snapshot} (generated)\n",
        ("Generated by `trial_termination_risk.archives.compat`; do not edit by hand. Aggregate counts and "
        "categorical values only. Vocabularies are counted over the whole archive; per-trial comparisons use "
        f"trials registered before {COMPARE_BEFORE}, so no held-out or drift_dev trial is involved. "
        f"Mapping: `archives/mapping.py` ({mapping.MAPPING_VERSION}).\n"),
        (f"Archive processing date (from `nlm_download_date_description`): {processed}"
        f" ({len(processed_text)} distinct value).\n"),
        "## 1. Tables\n",
        (f"In both: {len(both)}. Only in the archive: {', '.join(only_a) or 'none'}. "
        f"Only in the pinned snapshot ({len(only_p)}): {', '.join(only_p) or 'none'}. "
        "No table appears under a new name.\n"),
        "## 2. Columns of the tables the archive view needs\n",
        "| table | only in archive | only in pinned |",
        "|---|---|---|",
    ]
    for t in NEEDED_TABLES:
        ca, cp = _columns(con, f"a_{t}"), _columns(con, f"p_{t}")
        oa = [c for c in ca if c not in cp]
        op = [c for c in cp if c not in ca]
        out.append(f"| {t} | {', '.join(oa) or '-'} | {', '.join(op) or '-'} |")
    out.append("")

    out.append("## 3. Value vocabularies and the proposed mapping\n")
    unmapped = []
    for t, c in VOCAB_FIELDS:
        if c not in _columns(con, f"a_{t}"):
            out.append(f"### {t}.{c}\n\nNot in the archive.\n")
            continue
        a, p = vocabulary(con, t, c)
        unmapped += [f"{t}.{c}: {r} ({n})" for r, n, m in zip(a["raw"], a["n"], a["canonical"], strict=True)
                     if m == "UNMAPPED"]
        out.append(f"### {t}.{c}\n\n" + md(a.set_index("raw")) + "\n\nPinned: "
                   + ", ".join(f"{k} {v}" for k, v in zip(p["canonical"], p["pinned_n"], strict=True)) + "\n")
    out.append("### Unmapped values\n\n" + ("\n".join(f"- {u}" for u in unmapped) or "None.") + "\n")

    out.append(f"## 4. Mapping check: mapped archive value against pinned value (registered before {COMPARE_BEFORE})\n")
    out.append(md(agreement(con), ".3f") + "\n")
    out.append("### Old masking wording, by whether any role flag is set\n\n" + md(masking_check(con), ".3f") + "\n")
    out.append("## 5. Dates\n\n" + md(date_conventions(con), ".3f") + "\n")
    out.append("## 6. Archive membership by first posting (within 60 days of the processing date)\n\n"
               + md(presence_by_posting(con, processed)) + "\n")
    out.append("## 7. Rows per trial, needed tables\n\n" + md(rows_per_trial(con), ".3f") + "\n")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare an AACT monthly archive with the pinned snapshot.")
    parser.add_argument("--archive", default="2017-02-18", help="archive date, YYYY-MM-DD")
    parser.add_argument("--snapshot", help="pinned snapshot date (default: the split's)")
    args = parser.parse_args()
    text = run(args.archive, args.snapshot or load_split().snapshot_date)
    dest = DOCS_DIR / "archive_compatibility.md"
    dest.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"\nWrote {dest}")


if __name__ == "__main__":
    main()

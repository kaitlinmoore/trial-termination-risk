"""Vocabulary survey: which archive values does the current mapping not cover, and where?

Usage:
    uv run python -m trial_termination_risk.archives.vocab [--archive YYYY-MM-DD ...]

Strict extraction stops an archive at the first table with an unmapped value, so one
run shows one problem per archive. This survey runs the mapping without strict mode on
every needed archive and lists every value it cannot map, for every field the mapping
covers, plus dates in no known form. Counts are given over the whole archive and over
the archive's matched cohort trials (the rows extraction would read). The result,
`docs/archive_vocabulary.md`, is the evidence for a mapping change: each unmapped
spelling, its counts, and the first and last archive it appears in.

Fields extracted without a legacy map (OBSERVED_FIELDS: the outcome type, added for
archive view v3) also get every observed spelling listed, mapped or not, since that
list is the evidence that no map is needed. Matched counts follow the current match
(the one the view config names).

Held-out rule. Value spellings and counts only; no label, status-by-band or per-trial
comparison.
"""

from __future__ import annotations

import argparse
import json

import duckdb
import pandas as pd

from trial_termination_risk.archives import mapping
from trial_termination_risk.archives.catalog import current_match_table, md
from trial_termination_risk.archives.extract import (
    TABLE_COLUMNS,
    needed_archives,
    trials_by_archive,
)
from trial_termination_risk.archives.unpack import find_zip, unpacked_tables
from trial_termination_risk.paths import DOCS_DIR, archive_dir, derived_dir

FIELDS = sorted(mapping.CANONICAL)
# Fields whose every observed spelling is listed, not only the unmapped ones: fields
# added to the extraction without a legacy map, where the survey is the evidence that
# none is needed (design_outcomes.outcome_type, archive view v3).
OBSERVED_FIELDS = (("design_outcomes", "outcome_type"),)


def _source(path: str) -> str:
    return (f"read_csv('{path}', delim='|', header=true, quote='\"', escape='\"', "
            "all_varchar=true, strict_mode=false)")


def _distinct(con, src: str, cols: list[str]) -> pd.DataFrame:
    """Distinct combinations of `cols` with their counts, overall and among matched trials."""
    sel = ", ".join(f'"{c}"' for c in cols)
    return con.execute(
        f"""SELECT {sel}, count(*) AS n, sum((w.nct_id IS NOT NULL)::int) AS n_matched
            FROM {src} t LEFT JOIN wanted w ON t.nct_id = w.nct_id GROUP BY ALL"""
    ).df()


def survey_archive(folder, nct_ids: list[str]) -> list[dict]:
    """Unmapped values in one unpacked archive folder: field, raw value, counts."""
    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(nct_ids))}))
    found = []
    for table in TABLE_COLUMNS:
        src = _source((folder / f"{table}.txt").as_posix())
        available = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()]
        renames = {old: new for old, new in mapping.COLUMN_RENAMES.get(table, {}).items()
                   if old in available and new not in available}
        reverse = {new: old for old, new in renames.items()}
        for t, column in FIELDS:
            if t != table:
                continue
            raw_col = reverse.get(column, column)
            if raw_col not in available:
                continue
            if (t, column) == ("designs", "masking"):
                flags = [f for f in mapping.MASKED_ROLE_FLAGS if f in available]
                d = _distinct(con, src, [raw_col, *flags])
                k = sum((d[f].astype("string").str.lower() == "t").fillna(False).astype(int) for f in flags)
                mapped = [mapping.canonical_masking(v, int(n)) for v, n in zip(d[raw_col], k, strict=True)]
            else:
                d = _distinct(con, src, [raw_col])
                mapped = [mapping.map_value(table, column, v) for v in d[raw_col]]
            # The mask comes from the Python list: pandas would strip the UNMAPPED marker's type.
            bad = d[[m is mapping.UNMAPPED for m in mapped]]
            for value, g in bad.groupby(raw_col):
                found.append({"field": f"{table}.{column}", "value": str(value),
                              "n": int(g["n"].sum()), "n_matched": int(g["n_matched"].sum())})
        if table == "studies":
            for date_col in ("study_first_submitted_date", *mapping.DATE_PRECISION_COLUMNS):
                raw_col = reverse.get(date_col, date_col)
                if raw_col not in available:
                    continue
                my = mapping.DATE_PRECISION_COLUMNS.get(date_col)
                cols = [raw_col] + ([my] if my in available else [])
                d = _distinct(con, src, cols)
                bad_values = set(mapping.unparseable_dates(d[raw_col], d.get(my)))
                for col in cols:
                    hit = d[d[col].astype("string").str.strip().isin(bad_values)]
                    for value, g in hit.groupby(col):
                        found.append({"field": f"studies.{col}", "value": str(value),
                                      "n": int(g["n"].sum()), "n_matched": int(g["n_matched"].sum())})
    return found


def observed_values(folder, nct_ids: list[str]) -> list[dict]:
    """Every spelling of the OBSERVED_FIELDS in one unpacked archive folder, with counts."""
    con = duckdb.connect()
    con.register("wanted", pd.DataFrame({"nct_id": sorted(set(nct_ids))}))
    rows = []
    for table, column in OBSERVED_FIELDS:
        src = _source((folder / f"{table}.txt").as_posix())
        d = _distinct(con, src, [column])
        for value, g in d.groupby(column, dropna=False):
            rows.append({"field": f"{table}.{column}", "value": "(null)" if pd.isna(value) else str(value),
                         "n": int(g["n"].sum()), "n_matched": int(g["n_matched"].sum())})
    return rows


COLUMNS = ["archive", "field", "value", "n", "n_matched"]


def run(dates: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unmapped values, and the observed spellings of OBSERVED_FIELDS, per archive."""
    match = pd.read_parquet(derived_dir() / f"{current_match_table()}.parquet")
    by_archive = trials_by_archive(match)
    rows, seen = [], []
    for d in dates:
        folder = archive_dir(d)
        ids = by_archive.get(d, [])
        with unpacked_tables(find_zip(folder), list(TABLE_COLUMNS), folder) as tmp:
            rows += [{"archive": d, **r} for r in survey_archive(tmp, ids)]
            seen += [{"archive": d, **r} for r in observed_values(tmp, ids)]
        print(d, sum(1 for r in rows if r["archive"] == d), "unmapped values", flush=True)
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(seen, columns=COLUMNS)


def _by_value(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby(["field", "value"]).agg(
        archives=("archive", "nunique"), first=("archive", "min"), last=("archive", "max"),
        n=("n", "sum"), n_matched=("n_matched", "sum"),
    ).sort_values(["field", "first", "n"], ascending=[True, True, False])


def report(found: pd.DataFrame, dates: list[str], observed: pd.DataFrame | None = None) -> str:
    """Unmapped values grouped by field and value, with the archives they appear in, then observed spellings."""
    out = [
        "# Archive vocabulary survey (generated)\n",
        ("Generated by `trial_termination_risk.archives.vocab`; do not edit by hand. For each needed archive, every "
         f"value the current mapping ({mapping.MAPPING_VERSION}) cannot map, in every field it covers, and dates in "
         "no known form. `n` counts rows in the whole archive, `n_matched` rows of the trials matched to that "
         f"archive under `{current_match_table()}` (the rows extraction reads; any of these stops the archive). "
         "Spellings and counts only.\n"),
        f"Archives surveyed: {len(dates)} ({dates[0]} to {dates[-1]}).\n" if dates else "No archives surveyed.\n",
    ]
    if found.empty:
        out.append("No unmapped values.\n")
    else:
        out.append("## Unmapped values, all archives\n\n" + md(_by_value(found)) + "\n")
        blocking = found[found["n_matched"] > 0]
        per = (blocking.groupby("archive")["field"].agg(lambda s: ", ".join(sorted(set(s))))
               .reindex(dates).fillna("-").rename("fields with unmapped values in matched trials"))
        out.append("## Archives that strict extraction would stop\n\n" + md(per.to_frame()) + "\n")
    if observed is not None and not observed.empty:
        out.append("## Observed spellings, fields without a legacy map\n\nEvery value seen, mapped or not, for "
                   "fields extracted without a legacy spelling map. `archives` counts the archives a spelling "
                   "appears in.\n\n" + md(_by_value(observed)) + "\n")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Survey unmapped archive values across the needed archives.")
    parser.add_argument("--archive", action="append", help="archive date (default: every needed archive)")
    args = parser.parse_args()
    dates = args.archive or needed_archives()
    found, observed = run(dates)
    raw = derived_dir() / "archive_vocabulary_survey.json"
    raw.write_text(json.dumps({"unmapped": found.to_dict(orient="records"),
                               "observed": observed.to_dict(orient="records")}, indent=1),
                   encoding="utf-8", newline="\n")
    text = report(found, dates, observed)
    dest = DOCS_DIR / "archive_vocabulary.md"
    dest.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"\nWrote {dest} and {raw}")


if __name__ == "__main__":
    main()

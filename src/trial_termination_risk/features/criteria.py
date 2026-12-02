"""Format-independent counts from eligibility criteria text.

The registry has written the same criteria in two layouts:

- **archive** (records as AACT held them in 2017-2020): line breaks as `~`, text wrapped
  at a fixed width with indentation, bullets as `-`, wrapped lines indented under the
  bullet's text;
- **latest** (the pinned snapshot): one line per item, bullets as `*`, Markdown
  backslash escapes (`1\\.`, `\\[`), no wrapping.

A naive count of lines or bullet characters differs between the two by construction,
so the eligibility features would drift between views even when the criteria did not.
`count_items` counts the same thing in both: top-level list items under each heading.

Rules, in order, for each line:
1. Escapes are undone (`\\x` -> `x`) and the text is split on `~` and newlines.
2. A heading ("Inclusion Criteria:", "Key Exclusion Criteria", ...) opens a section.
3. A line starting with a bullet (`-`, `*`, `•`, ...) or an enumerator (`1.`, `2)`,
   `(3)`, `a.`, `(b)`, `iv.`) is an item marker.
4. A marker counts as a new item only when it is no deeper than the section's current
   list level (its indentation is at most that of the last counted marker). A deeper
   line is a wrapped continuation or a sub-item in the archive layout; the latest layout
   has no indentation, so every marker there is at the top level unless it is nested.
5. An unmarked line shallower than the current level (a paragraph between lists) ends
   the list, so the next marker starts a new level.

Agreement between views on drift_dev trials whose content hash is unchanged is the
check that this is format-independent (`checks.py`, `docs/feature_checks.md`).

Criteria length is the count of letters and digits (`drift.text_content`), which is
the same in both layouts. Text is read and counted in memory only; nothing is stored.
"""

from __future__ import annotations

import re

import pandas as pd

from trial_termination_risk.archives.drift import text_content
from trial_termination_risk.data.cohort import is_missing

_ESCAPE = re.compile(r"\\(.)")
_LINE_BREAK = re.compile(r"~|\r?\n")
_BULLET = re.compile(r"^(?:[-*•●·▪◦○]\s*|o\s)")
_ENUMERATOR = re.compile(
    r"^(?:\(?\d{1,3}(?:\.\d{1,3})*[.)]"  # 1.  1)  (1.  2.1.
    r"|\(\d{1,3}\)"  # (1)
    r"|\(?[a-zA-Z][.)](?=\s)"  # a.  b)  (c)
    r"|\(?[ivxIVX]{1,5}[.)](?=\s))"  # iv.  (ii)
)
_HEADING = re.compile(
    r"^(?:key\s+|main\s+|major\s+|general\s+)?(inclusion|exclusion)(?:\s+criteria)?\b[^:]{0,40}:?\s*$", re.IGNORECASE
)
_HEADING_INLINE = re.compile(r"^(?:key\s+|main\s+)?(inclusion|exclusion)\s+criteria\s*:", re.IGNORECASE)
SECTIONS = ("inclusion", "exclusion", "unsectioned")


def is_marker(line: str) -> bool:
    """True when a stripped line starts with a bullet or an enumerator."""
    return bool(_BULLET.match(line) or _ENUMERATOR.match(line))


def heading(line: str) -> str | None:
    """`inclusion` or `exclusion` when a stripped line is a section heading, else None."""
    m = _HEADING.match(line) or _HEADING_INLINE.match(line)
    return m.group(1).lower() if m else None


def count_items(text: str) -> dict[str, int]:
    """Top-level items per section: inclusion, exclusion, and unsectioned (before any heading)."""
    out = dict.fromkeys(SECTIONS, 0)
    section, level = "unsectioned", None
    for line in _LINE_BREAK.split(_ESCAPE.sub(r"\1", text)):
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        head = heading(stripped)
        if head:
            section, level = head, None
            continue
        if is_marker(stripped):
            if level is None or indent <= level:
                out[section] += 1
                level = indent
        elif level is not None and indent < level:
            level = None
    return out


def _missing(text: object) -> bool:
    """No usable criteria text: a missing value of any kind, or only whitespace."""
    return is_missing(text) or not str(text).strip()


def criteria_counts(criteria: pd.Series) -> pd.DataFrame:
    """Per trial: inclusion, exclusion and unsectioned item counts, and content length.

    All four are null when the criteria text is missing or empty; a trial with text
    but no list markers has counts of 0 and a positive length.
    """
    rows = []
    for text in criteria:
        if _missing(text):
            rows.append((None, None, None, None))
            continue
        c = count_items(str(text))
        rows.append((c["inclusion"], c["exclusion"], c["unsectioned"], len(text_content(str(text)))))
    out = pd.DataFrame(rows, index=criteria.index,
                       columns=["criteria_inclusion_count", "criteria_exclusion_count",
                                "criteria_unsectioned_count", "criteria_content_length"])
    return out.astype("Int64")

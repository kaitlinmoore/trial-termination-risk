"""Map AACT monthly-archive tables to the canonical forms of the pinned snapshot.

The archive view reads trials from old AACT monthly archives (2017-2020). Those archives
use other column names and other value spellings than the pinned 2026-11-01 snapshot:
`first_received_date` instead of `study_first_submitted_date`, "Phase 2" instead of
`PHASE2`, "Anticipated" instead of `ESTIMATED`, masking written as "Double Blind" or as a
list of masked roles instead of a count, and month-only dates set to the first of the
month instead of the last. Features are built the same way on either view, so every
archive value is translated here to the form the pinned snapshot uses.

Rules:
- Every field has an explicit list of legacy spellings. A value that is neither
  canonical nor listed is unmapped: strict mapping raises, so a new spelling in a later
  archive stops the extraction instead of becoming a silent NULL.
- Values already in canonical form pass through, so archives that already use the
  current spellings map to themselves.
- The mapping is an instrument: a change here changes the archive view. Bump
  MAPPING_VERSION and log it in docs/changelog.md.

Versions:
- archive_mapping_v1: renames, value maps, masking, month-only dates.
- archive_mapping_v2: allocation NULL becomes `NA` when the intervention model is
  SINGLE_GROUP (old archives leave allocation empty for single-group designs, where
  the pinned snapshot says `NA`). Strict mapping also covers dates: a non-empty date
  that does not parse, or a month-year text in neither known form, stops extraction
  instead of becoming a silent NULL.
- archive_mapping_v3: two spellings found in archives from 2017-09-06 on. Masking as a
  Title Case count ("None", "Single", "Double", "Triple", "Quadruple") maps to the
  canonical count; and allocation "N/A" (from 2020-06-01) maps to `NA`. Evidence in
  docs/archive_vocabulary.md and the changelog: where role flags are set the level
  always equals their count, and on pre-2017 registrations the mapped masking agrees
  with the pinned value for 98.9-99.5% of trials.

No version bump for `design_outcomes.outcome_type` (archive view v3). Its canonical
vocabulary is listed so strict mapping covers it, but every needed archive already
uses the pinned spellings, so no archive value is translated differently and every
other table extracts exactly as under v3.

The canonical vocabularies below are the values observed in the pinned snapshot
(docs/archive_compatibility.md lists both sides with counts).
"""

from __future__ import annotations

import re

import pandas as pd

from trial_termination_risk.data.cohort import canonical_status

MAPPING_VERSION = "archive_mapping_v3"

# Column renames, applied only when the old name is present and the new one is not.
# first_received_date equals study_first_submitted_date for every trial in both the
# 2017-02-18 archive and the pinned snapshot (checked in the compatibility report).
# last_changed_date is not renamed: its meaning (submitted or posted update date) is not
# confirmed, and no feature uses it.
COLUMN_RENAMES: dict[str, dict[str, str]] = {
    "studies": {"first_received_date": "study_first_submitted_date"},
}

# Canonical vocabularies (pinned 2026-11-01 snapshot), per (table, column).
CANONICAL: dict[tuple[str, str], frozenset[str]] = {
    ("studies", "study_type"): frozenset({"INTERVENTIONAL", "OBSERVATIONAL", "EXPANDED_ACCESS"}),
    ("studies", "phase"): frozenset(
        {"NA", "EARLY_PHASE1", "PHASE1", "PHASE1/PHASE2", "PHASE2", "PHASE2/PHASE3", "PHASE3", "PHASE4"}
    ),
    ("studies", "enrollment_type"): frozenset({"ACTUAL", "ESTIMATED"}),
    ("studies", "start_date_type"): frozenset({"ACTUAL", "ESTIMATED"}),
    ("studies", "primary_completion_date_type"): frozenset({"ACTUAL", "ESTIMATED"}),
    ("studies", "completion_date_type"): frozenset({"ACTUAL", "ESTIMATED"}),
    ("studies", "has_dmc"): frozenset({"t", "f"}),
    ("studies", "is_fda_regulated_drug"): frozenset({"t", "f"}),
    ("studies", "is_fda_regulated_device"): frozenset({"t", "f"}),
    ("sponsors", "agency_class"): frozenset(
        {"INDUSTRY", "OTHER", "NIH", "FED", "OTHER_GOV", "NETWORK", "INDIV", "AMBIG", "UNKNOWN"}
    ),
    ("sponsors", "lead_or_collaborator"): frozenset({"lead", "collaborator"}),
    ("designs", "allocation"): frozenset({"RANDOMIZED", "NON_RANDOMIZED", "NA"}),
    ("designs", "masking"): frozenset({"NONE", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE"}),
    ("designs", "primary_purpose"): frozenset(
        {
            "TREATMENT", "PREVENTION", "DIAGNOSTIC", "SUPPORTIVE_CARE", "SCREENING",
            "HEALTH_SERVICES_RESEARCH", "BASIC_SCIENCE", "DEVICE_FEASIBILITY", "ECT", "OTHER",
        }
    ),
    ("designs", "intervention_model"): frozenset(
        {"PARALLEL", "SINGLE_GROUP", "CROSSOVER", "SEQUENTIAL", "FACTORIAL"}
    ),
    ("design_groups", "group_type"): frozenset(
        {"EXPERIMENTAL", "ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "OTHER", "SHAM_COMPARATOR"}
    ),
    ("interventions", "intervention_type"): frozenset(
        {
            "DRUG", "OTHER", "DEVICE", "BEHAVIORAL", "PROCEDURE", "BIOLOGICAL", "DIETARY_SUPPLEMENT",
            "DIAGNOSTIC_TEST", "RADIATION", "COMBINATION_PRODUCT", "GENETIC",
        }
    ),
    ("eligibilities", "gender"): frozenset({"ALL", "FEMALE", "MALE"}),
    ("eligibilities", "healthy_volunteers"): frozenset({"t", "f"}),
    ("countries", "removed"): frozenset({"t", "f"}),
    # Every needed archive already writes these lower-case forms (docs/archive_vocabulary.md),
    # so there is no legacy map; listing the vocabulary makes strict mapping stop on any
    # other spelling instead of letting it fall out of the outcome counts.
    ("design_outcomes", "outcome_type"): frozenset({"primary", "secondary", "other"}),
    ("calculated_values", "has_us_facility"): frozenset({"t", "f"}),
    ("calculated_values", "has_single_facility"): frozenset({"t", "f"}),
}

_STATUSES = (
    "Completed", "Recruiting", "Unknown status", "Active, not recruiting", "Terminated",
    "Not yet recruiting", "Withdrawn", "Enrolling by invitation", "Suspended", "Withheld",
    "Available", "No longer available", "Approved for marketing", "Temporarily not available",
)
CANONICAL[("studies", "overall_status")] = frozenset(canonical_status(s) for s in _STATUSES)

# Legacy spelling -> canonical value. None means "no value" in the canonical form
# (for example study_type 'N/A', which AACT used for withheld records, is NULL now).
_DATE_TYPE = {"Actual": "ACTUAL", "Anticipated": "ESTIMATED", "Estimated": "ESTIMATED"}
_BOOL = {"t": "t", "f": "f"}
LEGACY: dict[tuple[str, str], dict[str, str | None]] = {
    ("studies", "study_type"): {
        "Interventional": "INTERVENTIONAL",
        "Observational": "OBSERVATIONAL",
        "Observational [Patient Registry]": "OBSERVATIONAL",
        "Expanded Access": "EXPANDED_ACCESS",
        "N/A": None,
    },
    ("studies", "phase"): {
        "N/A": "NA",
        "Early Phase 1": "EARLY_PHASE1",
        "Phase 1": "PHASE1",
        "Phase 1/Phase 2": "PHASE1/PHASE2",
        "Phase 2": "PHASE2",
        "Phase 2/Phase 3": "PHASE2/PHASE3",
        "Phase 3": "PHASE3",
        "Phase 4": "PHASE4",
    },
    ("studies", "overall_status"): {s: canonical_status(s) for s in _STATUSES},
    ("studies", "enrollment_type"): _DATE_TYPE,
    ("studies", "start_date_type"): _DATE_TYPE,
    ("studies", "primary_completion_date_type"): _DATE_TYPE,
    ("studies", "completion_date_type"): _DATE_TYPE,
    ("studies", "has_dmc"): _BOOL,
    ("studies", "is_fda_regulated_drug"): _BOOL,
    ("studies", "is_fda_regulated_device"): _BOOL,
    ("sponsors", "agency_class"): {"Industry": "INDUSTRY", "Other": "OTHER", "NIH": "NIH", "U.S. Fed": "FED"},
    ("sponsors", "lead_or_collaborator"): {},
    # 'Random Sample' (observational designs only) has no canonical counterpart; it is
    # left unmapped on purpose so that it stops extraction if it ever reaches a cohort trial.
    # 'N/A' is how archives from 2020-06-01 write a single-group design's allocation (v3).
    ("designs", "allocation"): {"Randomized": "RANDOMIZED", "Non-Randomized": "NON_RANDOMIZED", "N/A": "NA"},
    ("designs", "masking"): {},  # derived by canonical_masking, not by lookup
    ("designs", "primary_purpose"): {
        "Treatment": "TREATMENT",
        "Prevention": "PREVENTION",
        "Diagnostic": "DIAGNOSTIC",
        "Supportive Care": "SUPPORTIVE_CARE",
        "Screening": "SCREENING",
        "Health Services Research": "HEALTH_SERVICES_RESEARCH",
        "Basic Science": "BASIC_SCIENCE",
        "Device Feasibility": "DEVICE_FEASIBILITY",
        "Educational/Counseling/Training": "ECT",
        "Other": "OTHER",
    },
    ("designs", "intervention_model"): {
        "Parallel Assignment": "PARALLEL",
        "Single Group Assignment": "SINGLE_GROUP",
        "Crossover Assignment": "CROSSOVER",
        "Sequential Assignment": "SEQUENTIAL",
        "Factorial Assignment": "FACTORIAL",
    },
    # 'Case', 'Control' and 'Treatment Comparison' (observational arms) are left unmapped.
    ("design_groups", "group_type"): {
        "Experimental": "EXPERIMENTAL",
        "Active Comparator": "ACTIVE_COMPARATOR",
        "Placebo Comparator": "PLACEBO_COMPARATOR",
        "No Intervention": "NO_INTERVENTION",
        "Other": "OTHER",
        "Sham Comparator": "SHAM_COMPARATOR",
    },
    ("interventions", "intervention_type"): {
        "Drug": "DRUG",
        "Other": "OTHER",
        "Device": "DEVICE",
        "Behavioral": "BEHAVIORAL",
        "Procedure": "PROCEDURE",
        "Biological": "BIOLOGICAL",
        "Dietary Supplement": "DIETARY_SUPPLEMENT",
        "Diagnostic Test": "DIAGNOSTIC_TEST",
        "Radiation": "RADIATION",
        "Combination Product": "COMBINATION_PRODUCT",
        "Genetic": "GENETIC",
    },
    ("eligibilities", "gender"): {"All": "ALL", "Female": "FEMALE", "Male": "MALE"},
    ("eligibilities", "healthy_volunteers"): {"No": "f", "Accepts Healthy Volunteers": "t"},
    ("countries", "removed"): _BOOL,
    ("calculated_values", "has_us_facility"): _BOOL,
    ("calculated_values", "has_single_facility"): _BOOL,
}

# Masking. The pinned snapshot records masking as the number of masked roles (NONE,
# SINGLE ... QUADRUPLE), and the four *_masked flags say which roles. The 2017 archive
# mixes the old wording ("Open Label", "Double Blind") with the new one (a list of the
# masked roles), and carries the flags for most masked designs. From 2017-09-06 archives
# write the count itself in Title Case ("Double"), and "None" for no masking (v3).
MASKED_ROLE_FLAGS = ("subject_masked", "caregiver_masked", "investigator_masked", "outcomes_assessor_masked")
_ROLE_NAMES = {"Participant", "Care Provider", "Investigator", "Outcomes Assessor"}
_BY_COUNT = {0: "NONE", 1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE", 4: "QUADRUPLE"}
_UNMASKED = {"Open Label", "No masking", "None (Open Label)"}
_OLD_BLIND = {"Single Blind": "SINGLE", "Double Blind": "DOUBLE", "Double-Blind": "DOUBLE"}
_TITLE_COUNT = {"None": "NONE", "Single": "SINGLE", "Double": "DOUBLE", "Triple": "TRIPLE", "Quadruple": "QUADRUPLE"}


def canonical_masking(raw: object, flags_true: int) -> str | None:
    """Canonical masking from the archive's masking text and its count of true role flags.

    - Already canonical: unchanged.
    - "Open Label" or "No masking": NONE.
    - The count in Title Case ("None", "Double"), as written from 2017-09-06 (v3): that
      count, also when no role flag is set (about 6,000 "Double" records per archive have none).
    - A list of masked roles ("Participant, Investigator"): by the number of roles.
    - Old wording ("Double Blind", "Single Blind"): by the number of true role flags
      when any flag is set, otherwise the wording's own level (DOUBLE or SINGLE). That
      fallback is an assumption, since an old "Double Blind" could mean any number of
      masked roles from two up; the compatibility report measures how often it agrees
      with the pinned record.
    Returns the sentinel UNMAPPED for anything else.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or raw is pd.NA:
        return None
    text = str(raw).strip()
    if text in CANONICAL[("designs", "masking")]:
        return text
    if text in _UNMASKED:
        return "NONE"
    if text in _TITLE_COUNT:
        return _TITLE_COUNT[text]
    roles = [r.strip() for r in text.split(",")]
    if all(r in _ROLE_NAMES for r in roles) and len(set(roles)) == len(roles):
        return _BY_COUNT[len(roles)]
    if text in _OLD_BLIND:
        return _BY_COUNT[flags_true] if flags_true > 0 else _OLD_BLIND[text]
    return UNMAPPED


class _Unmapped(str):
    """Marker for a value with no canonical form (kept distinct from a legitimate None)."""


UNMAPPED = _Unmapped("<unmapped>")


def map_value(table: str, column: str, value: object) -> str | None:
    """Canonical form of one value, None for missing, UNMAPPED when it has no mapping."""
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text == "":
        return None
    if text in CANONICAL[(table, column)]:
        return text
    legacy = LEGACY.get((table, column), {})
    if text in legacy:
        return legacy[text]
    return UNMAPPED


# Month-only dates. Old records give some dates as month and year only ("March 2017").
# The 2017 archive stores those as the first of the month; the pinned snapshot stores
# them as the last day of the month. The *_month_year column says which dates are
# month-only: text like "March 2017" in old archives, "2017-03" in current ones.
DATE_PRECISION_COLUMNS = {
    "start_date": "start_month_year",
    "primary_completion_date": "primary_completion_month_year",
    "completion_date": "completion_month_year",
}
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_MONTH_ONLY = re.compile(rf"^(?:(?:{_MONTHS}) \d{{4}}|\d{{4}}-\d{{2}})$")
# Full dates in *_month_year: "February 14, 2017" in old archives, "2017-02-14" in current ones.
_FULL_DATE = re.compile(rf"^(?:(?:{_MONTHS}) \d{{1,2}}, \d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def is_month_only(month_year: pd.Series) -> pd.Series:
    """True where the *_month_year text has a month and year but no day."""
    return month_year.astype("string").str.strip().str.fullmatch(_MONTH_ONLY).fillna(False).astype(bool)


def canonical_dates(date: pd.Series, month_year: pd.Series) -> pd.Series:
    """Dates as datetimes, with month-only dates moved to the last day of their month."""
    parsed = pd.to_datetime(date, errors="coerce")
    month_only = is_month_only(month_year)
    month_end = parsed + pd.offsets.MonthEnd(0)
    return parsed.where(~month_only, month_end)


def unparseable_dates(date: pd.Series, month_year: pd.Series | None) -> list[str]:
    """Raw date or month-year values in no known form (empty list if all are known).

    Dates must be ISO (every archive checked so far writes them so); month-year text
    must be month-only or a full date in one of the two spellings above. Anything else
    would be coerced to NULL, so strict mapping treats it as unmapped.
    """
    bad: set[str] = set()
    d = date.astype("string").str.strip()
    d = d[d.notna() & (d != "")]
    bad |= set(d[~d.str.fullmatch(_ISO_DATE) | pd.to_datetime(d, errors="coerce").isna()])
    if month_year is not None:
        m = month_year.astype("string").str.strip()
        m = m[m.notna() & (m != "")]
        bad |= set(m[~(m.str.fullmatch(_MONTH_ONLY) | m.str.fullmatch(_FULL_DATE))])
    return sorted(bad)


SINGLE_GROUP = "SINGLE_GROUP"


def allocation_for_single_group(allocation: pd.Series, intervention_model: pd.Series) -> pd.Series:
    """Allocation with NULL set to `NA` where the (canonical) intervention model is single-group.

    A single-group design has nothing to allocate between. The pinned snapshot records
    that as `NA`; the 2017 archives leave the field empty. Only NULLs change: a stated
    allocation on a single-group design (which happens) is kept as written.
    """
    fill = allocation.isna() & (intervention_model.astype("string") == SINGLE_GROUP).fillna(False)
    return allocation.astype("string").mask(fill, "NA")


class UnmappedValues(ValueError):
    """Raised by strict mapping; `found` maps (table, column) to the unmapped raw values."""

    def __init__(self, found: dict[tuple[str, str], list[str]]):
        self.found = found
        detail = "; ".join(f"{t}.{c}: {vals[:10]}" for (t, c), vals in found.items())
        super().__init__(f"values with no canonical form ({MAPPING_VERSION}): {detail}")


def _mapped_column(values: list, index: pd.Index) -> tuple[pd.Series, pd.Series]:
    """A string column from mapped values, and the mask of values that were UNMAPPED.

    The mask is taken from the Python list, before a Series exists: pandas' string
    dtype stores plain str, so the UNMAPPED marker cannot be recognized after conversion.
    """
    bad = [v is UNMAPPED for v in values]
    column = pd.Series([None if b else v for v, b in zip(values, bad, strict=True)], index=index, dtype="string")
    return column, pd.Series(bad, index=index, dtype=bool)


def map_table(table: str, df: pd.DataFrame, strict: bool = True) -> tuple[pd.DataFrame, dict]:
    """Rename columns and map values of one archive table to canonical forms.

    Returns the mapped frame and a dict of unmapped raw values per (table, column).
    With `strict`, any unmapped value raises UnmappedValues; otherwise unmapped values
    become NULL and are reported. Columns without a value map are passed through.
    In `designs`, a NULL allocation on a single-group design becomes `NA` (v2). In
    `studies`, dates in no known form are unmapped (v2), month-only dates are moved to
    month end, and a boolean `<date>_month_only` column records which dates were month-only.
    """
    out = df.copy()
    renames = {old: new for old, new in COLUMN_RENAMES.get(table, {}).items() if old in out and new not in out}
    out = out.rename(columns=renames)
    unmapped: dict[tuple[str, str], list[str]] = {}

    for (t, column) in CANONICAL:
        if t != table or column not in out or (t, column) == ("designs", "masking"):
            continue
        raw = out[column]
        out[column], bad = _mapped_column([map_value(table, column, v) for v in raw], raw.index)
        if bad.any():
            unmapped[(table, column)] = sorted(raw[bad].astype(str).unique())

    if table == "designs" and "allocation" in out and "intervention_model" in out:
        out["allocation"] = allocation_for_single_group(out["allocation"], out["intervention_model"])

    if table == "designs" and "masking" in out:
        flags = sum(
            (out[f].astype("string").str.lower() == "t").fillna(False).astype(int)
            for f in MASKED_ROLE_FLAGS
            if f in out
        )
        if isinstance(flags, int):  # no flag columns present
            flags = pd.Series(0, index=out.index)
        raw = out["masking"]
        values = [canonical_masking(m, int(k)) for m, k in zip(raw, flags, strict=True)]
        out["masking"], bad = _mapped_column(values, out.index)
        if bad.any():
            unmapped[("designs", "masking")] = sorted(raw[bad].astype(str).unique())

    if table == "studies":
        for date_col in ("study_first_submitted_date", *DATE_PRECISION_COLUMNS):
            if date_col in out:
                my_col = DATE_PRECISION_COLUMNS.get(date_col)
                bad_dates = unparseable_dates(out[date_col], out.get(my_col))
                if bad_dates:
                    unmapped[(table, date_col)] = bad_dates
        for date_col, my_col in DATE_PRECISION_COLUMNS.items():
            if date_col in out and my_col in out:
                out[f"{date_col}_month_only"] = is_month_only(out[my_col]) & out[date_col].notna()
                out[date_col] = canonical_dates(out[date_col], out[my_col])

    if table == "countries" and "removed" in out:
        # Old archives write only 't' (removed); a country still listed is NULL there and
        # 'f' in the pinned snapshot.
        out["removed"] = out["removed"].fillna("f")

    if table == "eligibilities":
        for col in ("minimum_age", "maximum_age"):
            if col in out:
                # 'N/A' (no limit) in old archives is NULL in the pinned snapshot.
                out[col] = out[col].astype("string").replace({"N/A": None})

    if strict and unmapped:
        raise UnmappedValues(unmapped)
    return out, unmapped

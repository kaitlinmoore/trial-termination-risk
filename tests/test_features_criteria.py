"""Format-independent criteria counts: the archive layout and the latest layout count the same.

All texts are invented. Each pair writes the same content in the two registry layouts.
"""

import pandas as pd
import pytest

from trial_termination_risk.archives.drift import text_content
from trial_termination_risk.features.criteria import count_items, criteria_counts

PAIRS = {
    "bullets with wrapping": (
        ("~        Inclusion Criteria:~~          -  Adults with a diagnosis confirmed by~             biopsy.~"
        "~          -  Informed consent.~~        Exclusion Criteria:~~          -  Pregnancy.~"),
        ("Inclusion Criteria:~* Adults with a diagnosis confirmed by biopsy.~* Informed consent.~~"
        "Exclusion Criteria:~* Pregnancy."),
        {"inclusion": 2, "exclusion": 1, "unsectioned": 0},
    ),
    # A wrapped line that happens to start like an enumerator ("b) ...") is a continuation.
    "continuation that looks like a marker": (
        ("~        Inclusion Criteria:~~          -  Adequate function: a) platelets over 100;~"
        "             b) hemoglobin over 9.~~          -  Age 18 or over.~"),
        "Inclusion Criteria:~* Adequate function: a) platelets over 100; b) hemoglobin over 9.~* Age 18 or over.",
        {"inclusion": 2, "exclusion": 0, "unsectioned": 0},
    ),
    # Escaped enumerators in the latest layout; right-aligned numbers in the archive.
    "numbered with escapes": (
        ("~        Exclusion Criteria:~~          9. Item nine.~~         10. Item ten.~~         11. Item~"
        "             eleven.~"),
        "Exclusion Criteria:~~9\\. Item nine.~10\\. Item ten.~11\\. Item eleven.",
        {"inclusion": 0, "exclusion": 3, "unsectioned": 0},
    ),
    # A paragraph between two lists ends the first one; the second list starts again.
    "paragraph between lists": (
        ("~        Exclusion Criteria:~~          1. First.~          2. Second.~~        For part B only:~"
        "~          1. Third.~"),
        "Exclusion Criteria:~1\\. First.~2\\. Second.~For part B only:~1\\. Third.",
        {"inclusion": 0, "exclusion": 3, "unsectioned": 0},
    ),
    "items before any heading": (
        "~          -  Adults.~~          -  Consent.~",
        "* Adults.~* Consent.",
        {"inclusion": 0, "exclusion": 0, "unsectioned": 2},
    ),
}


@pytest.mark.parametrize("name", list(PAIRS))
def test_both_layouts_give_the_same_counts(name):
    archive, latest, want = PAIRS[name]
    assert text_content(archive) == text_content(latest.replace("\\", ""))  # the pair is the same content
    assert count_items(archive) == want
    assert count_items(latest) == want


def test_nested_items_count_once_at_the_top_level():
    text = "Inclusion Criteria:~* Adequate organ function:~  * kidney~  * liver~* Consent."
    assert count_items(text)["inclusion"] == 2


@pytest.mark.parametrize("heading", ["Inclusion Criteria:", "Key Inclusion Criteria:", "INCLUSION CRITERIA",
                                     "Inclusion criteria for part A:"])
def test_heading_spellings(heading):
    assert count_items(f"{heading}~* One.~* Two.")["inclusion"] == 2


def test_criteria_counts_nulls_and_lengths():
    s = pd.Series(["Inclusion Criteria:~* Age 18.", None, "", "Free text only, no list."], index=list("abcd"))
    out = criteria_counts(s)
    assert out.loc["a"].tolist() == [1, 0, 0, len("inclusioncriteriaage18")]
    assert out.loc[["b", "c"]].isna().all().all()  # no text: null, not zero
    assert out.loc["d", "criteria_inclusion_count"] == 0 and out.loc["d", "criteria_content_length"] > 0
    assert (out.dtypes == "Int64").all()

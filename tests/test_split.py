"""Split assignment tests: band boundaries, missing dates, malformed band layouts."""

import copy
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.data.split import assign_band, assign_bands, load_split, parse_split

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def split():
    return load_split(FIXTURES / "split_example.json")


@pytest.mark.parametrize(
    ("reg_date", "band"),
    [
        ("2007-12-31", None),  # before the first band
        ("2008-01-01", "train"),  # first day of the first band
        ("2014-12-31", "train"),  # last day of train
        ("2015-01-01", "validation"),  # first day of validation
        ("2016-12-31", "validation"),
        ("2017-01-01", "heldout"),
        ("2018-12-31", "heldout"),  # last day of held-out
        ("2019-01-01", None),  # after the last band
        (date(2015, 6, 1), "validation"),  # date objects work too
        (pd.Timestamp("2017-03-02"), "heldout"),
    ],
)
def test_boundary_years(split, reg_date, band):
    assert assign_band(reg_date, split) == band


@pytest.mark.parametrize("missing", [None, "", float("nan"), pd.NaT, "not a date"])
def test_missing_registration_date_gets_no_band(split, missing):
    assert assign_band(missing, split) is None


def test_assign_bands_on_frame(split):
    frame = pd.DataFrame(
        {"study_first_submitted_date": ["2008-03-01", "2016-01-01", None, "2018-07-07"]}
    )
    assert assign_bands(frame, split).tolist() == ["train", "validation", None, "heldout"]


def _raw():
    return json.loads((FIXTURES / "split_example.json").read_text(encoding="utf-8"))


def test_gap_between_bands_is_rejected():
    raw = copy.deepcopy(_raw())
    raw["bands"]["validation"]["first_year"] = 2016  # 2015 now belongs to no band
    with pytest.raises(ValueError, match="gap"):
        parse_split(raw)


def test_overlap_between_bands_is_rejected():
    raw = copy.deepcopy(_raw())
    raw["bands"]["heldout"]["first_year"] = 2016
    with pytest.raises(ValueError, match="overlap"):
        parse_split(raw)


def test_inverted_band_is_rejected():
    raw = copy.deepcopy(_raw())
    raw["bands"]["train"]["first_year"] = 2015
    with pytest.raises(ValueError, match="starts after"):
        parse_split(raw)


def test_project_split_is_proposed_and_keyed_on_registration_date():
    split = load_split()  # configs/split_v1.json
    assert split.status == "proposed"
    assert split.key_field == "study_first_submitted_date"
    assert [b.name for b in split.bands] == ["train", "validation", "heldout"]

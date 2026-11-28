"""Split assignment tests: band boundaries, the development role, missing dates, malformed layouts."""

import copy
import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from trial_termination_risk.data.split import (
    MODELING_BANDS,
    assign_band,
    assign_bands,
    assign_role,
    assign_roles,
    load_split,
    parse_split,
)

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


@pytest.mark.parametrize(
    ("reg_date", "role"),
    [
        ("2018-12-31", "heldout"),
        ("2019-01-01", "drift_dev"),  # first day of the development range
        ("2019-12-31", "drift_dev"),
        ("2020-01-01", None),  # after every role
        ("2007-12-31", None),
        (None, None),
    ],
)
def test_assign_role(split, reg_date, role):
    assert assign_role(reg_date, split) == role


def test_development_role_is_never_a_band(split):
    # assign_band is what modeling code asks; it must not hand out drift_dev trials.
    assert assign_band("2019-06-01", split) is None
    assert "drift_dev" not in MODELING_BANDS


def test_assign_roles_on_frame(split):
    frame = pd.DataFrame({"study_first_submitted_date": ["2008-03-01", "2019-05-05", "2021-01-01"]})
    assert assign_roles(frame, split).tolist() == ["train", "drift_dev", None]


def test_split_without_development_entry_still_parses():
    raw = copy.deepcopy(_raw())
    del raw["development"]
    split = parse_split(raw)
    assert split.development is None
    assert assign_role("2019-06-01", split) is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"first_year": 2018}, "overlaps a modeling band"),
        ({"role": "train"}, "role must be"),
        ({"modeling_band": True}, "cannot be a modeling band"),
        ({"first_year": 2020, "last_year": 2019}, "starts after"),
    ],
)
def test_malformed_development_entry_is_rejected(change, message):
    raw = copy.deepcopy(_raw())
    raw["development"].update(change)
    with pytest.raises(ValueError, match=message):
        parse_split(raw)


def test_project_split_is_approved_and_keyed_on_registration_date():
    split = load_split()  # configs/split_v1.json
    assert split.status == "approved"
    assert split.key_field == "study_first_submitted_date"
    assert [(b.name, b.first_year, b.last_year) for b in split.bands] == [
        ("train", 2008, 2014),
        ("validation", 2015, 2016),
        ("heldout", 2017, 2018),
    ]
    assert (split.development.name, split.development.first_year) == ("drift_dev", 2019)
    assert split.last_year == 2019

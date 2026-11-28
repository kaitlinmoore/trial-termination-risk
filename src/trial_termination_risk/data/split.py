"""Temporal split: assigns each trial to train, validation or held-out by registration year.

The split is defined in `configs/split_v*.json` before any content analysis, and is
keyed on registration (first-submitted) date because that is known for every trial on
day one. Start date is not used: it can be revised after registration and is sometimes
missing, so splitting on it would let later information decide which band a trial is in.

Bands are contiguous, non-overlapping ranges of registration years, in time order.
Held-out is the last band. A trial outside every band, or with no registration date,
gets no band (None) rather than being forced into one.

The split may also name a development range after held-out (role `drift_dev`). Those
trials pass the cohort filters but are not a modeling band: they exist for drift
measurement and pipeline development, so that work never needs to look at held-out.
`assign_band` never returns a development role; only `assign_role` does, which keeps
code that asks for a band from picking them up by accident.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from trial_termination_risk.paths import CONFIG_DIR

BAND_ORDER = ("train", "validation", "heldout")
# The modeling bands, by name. A development role is never one of these.
MODELING_BANDS = frozenset(BAND_ORDER)
DEVELOPMENT_ROLE = "drift_dev"
# Every role a cohort-table row can have, in time order.
ROLES = (*BAND_ORDER, DEVELOPMENT_ROLE)


@dataclass(frozen=True)
class Band:
    """One band: registration years first_year..last_year, both inclusive."""

    name: str
    first_year: int
    last_year: int

    def contains(self, year: int) -> bool:
        return self.first_year <= year <= self.last_year


@dataclass(frozen=True)
class SplitConfig:
    version: str
    status: str
    key_field: str
    bands: tuple[Band, ...]
    # Registration years after held-out kept for drift and pipeline work; None if unused.
    development: Band | None = None
    # The cohort rule and snapshot the split was set on, when the file records them.
    cohort_config: str | None = None
    snapshot_date: str | None = None

    @property
    def last_year(self) -> int:
        """Last registration year with any role (development included)."""
        return (self.development or self.bands[-1]).last_year


def parse_split(raw: dict) -> SplitConfig:
    """Build a SplitConfig from the JSON structure and check the bands are well formed.

    Checks: all three bands present, each first_year <= last_year, and bands in time
    order with no overlap and no gap (a gap would silently drop trials). An optional
    `development` entry must use the drift_dev role, say it is not a modeling band, and
    start after held-out ends, so it can never take trials from a modeling band.
    """
    bands = tuple(
        Band(name, int(raw["bands"][name]["first_year"]), int(raw["bands"][name]["last_year"]))
        for name in BAND_ORDER
    )
    for band in bands:
        if band.first_year > band.last_year:
            raise ValueError(f"band {band.name} starts after it ends")
    for earlier, later in itertools.pairwise(bands):
        if later.first_year != earlier.last_year + 1:
            raise ValueError(f"bands {earlier.name} and {later.name} overlap or leave a gap")
    development = None
    if raw.get("development"):
        dev = raw["development"]
        if dev.get("role") != DEVELOPMENT_ROLE:
            raise ValueError(f"development role must be {DEVELOPMENT_ROLE!r}")
        if dev.get("modeling_band", False) is not False:
            raise ValueError("the development range cannot be a modeling band")
        development = Band(DEVELOPMENT_ROLE, int(dev["first_year"]), int(dev["last_year"]))
        if development.first_year > development.last_year:
            raise ValueError("development range starts after it ends")
        if development.first_year <= bands[-1].last_year:
            raise ValueError("development range overlaps a modeling band")
    return SplitConfig(
        version=raw["version"],
        status=raw["status"],
        key_field=raw["key_field"],
        bands=bands,
        development=development,
        cohort_config=raw.get("cohort_config"),
        snapshot_date=raw.get("snapshot_date"),
    )


def load_split(path: Path | None = None) -> SplitConfig:
    """Read a split JSON (default: configs/split_v1.json)."""
    path = path or CONFIG_DIR / "split_v1.json"
    return parse_split(json.loads(path.read_text(encoding="utf-8")))


def _year(value: object) -> int | None:
    """Registration year from a date, datetime, ISO string or Timestamp; None if missing."""
    # pd.NaT passes isinstance(..., datetime), so test for missing values first.
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, (date, datetime)):
        return value.year
    ts = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(ts) else ts.year


def assign_band(registration_date: object, split: SplitConfig) -> str | None:
    """Band name for one trial's registration date, or None if it falls in no band."""
    year = _year(registration_date)
    if year is None:
        return None
    for band in split.bands:
        if band.contains(year):
            return band.name
    return None


def assign_role(registration_date: object, split: SplitConfig) -> str | None:
    """Modeling band, the development role, or None for a registration date."""
    band = assign_band(registration_date, split)
    if band is not None:
        return band
    year = _year(registration_date)
    if year is not None and split.development is not None and split.development.contains(year):
        return split.development.name
    return None


def assign_bands(frame: pd.DataFrame, split: SplitConfig) -> pd.Series:
    """`assign_band` over the split's key column; unassigned rows hold None, not NaN."""
    # Built as an object Series directly: Series.map would turn None into NaN.
    return pd.Series(
        [assign_band(v, split) for v in frame[split.key_field]],
        index=frame.index,
        dtype=object,
    )


def assign_roles(frame: pd.DataFrame, split: SplitConfig) -> pd.Series:
    """`assign_role` over the split's key column; rows with no role hold None."""
    return pd.Series(
        [assign_role(v, split) for v in frame[split.key_field]],
        index=frame.index,
        dtype=object,
    )

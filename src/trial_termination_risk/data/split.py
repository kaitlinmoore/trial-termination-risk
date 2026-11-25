"""Temporal split: assigns each trial to train, validation or held-out by registration year.

The split is defined in `configs/split_v*.json` before any content analysis, and is
keyed on registration (first-submitted) date because that is known for every trial on
day one. Start date is not used: it can be revised after registration and is sometimes
missing, so splitting on it would let later information decide which band a trial is in.

Bands are contiguous, non-overlapping ranges of registration years, in time order.
Held-out is the last band. A trial outside every band, or with no registration date,
gets no band (None) rather than being forced into one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from trial_termination_risk.paths import CONFIG_DIR

BAND_ORDER = ("train", "validation", "heldout")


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


def parse_split(raw: dict) -> SplitConfig:
    """Build a SplitConfig from the JSON structure and check the bands are well formed.

    Checks: all three bands present, each first_year <= last_year, and bands in time
    order with no overlap and no gap (a gap would silently drop trials).
    """
    bands = tuple(
        Band(name, int(raw["bands"][name]["first_year"]), int(raw["bands"][name]["last_year"]))
        for name in BAND_ORDER
    )
    for band in bands:
        if band.first_year > band.last_year:
            raise ValueError(f"band {band.name} starts after it ends")
    for earlier, later in zip(bands, bands[1:]):
        if later.first_year != earlier.last_year + 1:
            raise ValueError(f"bands {earlier.name} and {later.name} overlap or leave a gap")
    return SplitConfig(
        version=raw["version"], status=raw["status"], key_field=raw["key_field"], bands=bands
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


def assign_bands(frame: pd.DataFrame, split: SplitConfig) -> pd.Series:
    """`assign_band` over the split's key column; unassigned rows hold None, not NaN."""
    # Built as an object Series directly: Series.map would turn None into NaN.
    return pd.Series(
        [assign_band(v, split) for v in frame[split.key_field]],
        index=frame.index,
        dtype=object,
    )

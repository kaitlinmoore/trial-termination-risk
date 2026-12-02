"""Cohort rule: which ClinicalTrials.gov records are in the study population, and their labels.

The rule lives in `configs/cohort_v*.yaml`; this module only applies it. Keeping the
values in config means a change to the population is a visible, logged config change
rather than an edit buried in code.

The input is one row per trial with the lead sponsor's class already joined in
(see `aact.cohort_candidates`). Matching is done on canonical strings because AACT has
used both "Phase 2" and "PHASE2" spellings across releases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from trial_termination_risk.paths import CONFIG_DIR


@dataclass(frozen=True)
class LabelRule:
    """Status-to-label rule: which canonical statuses are 1, 0, or excluded and why.

    `excluded` maps each unlabeled status to its exclusion reason (withdrawn, suspended,
    unknown, open). `sensitivity_as_terminated` lists excluded statuses that the
    sensitivity label counts as terminated. A status in none of these is not covered by
    the rule; callers treat that as an error rather than guess a label.
    """

    positive: frozenset[str]
    negative: frozenset[str]
    excluded: dict[str, str]
    sensitivity_as_terminated: frozenset[str]

    @property
    def known_statuses(self) -> frozenset[str]:
        return self.positive | self.negative | frozenset(self.excluded)

    @property
    def exclusion_reasons(self) -> frozenset[str]:
        return frozenset(self.excluded.values())

    def label(self, status: str | None) -> int | None:
        """1, 0, or None (excluded). Raises KeyError for a status the rule doesn't cover."""
        if status in self.positive:
            return 1
        if status in self.negative:
            return 0
        if status in self.excluded:
            return None
        raise KeyError(f"status {status!r} is not covered by the label rule")

    def sensitivity_label(self, status: str | None) -> int | None:
        """The label, except statuses in `sensitivity_as_terminated` count as 1."""
        if status in self.sensitivity_as_terminated:
            return 1
        return self.label(status)

    def exclusion_reason(self, status: str | None) -> str | None:
        """Why a trial has no label (None when it has one). KeyError if not covered."""
        if status in self.positive or status in self.negative:
            return None
        if status in self.excluded:
            return self.excluded[status]
        raise KeyError(f"status {status!r} is not covered by the label rule")


def parse_label_rule(raw: dict) -> LabelRule:
    """Build a LabelRule from the config's `labels` block, checking it is unambiguous.

    Each status may appear in only one of positive, negative and excluded, and the
    sensitivity statuses must be excluded ones (relabeling a labeled status would not be
    a sensitivity analysis of the exclusion).
    """
    positive = frozenset(canonical_status(v) for v in raw["positive"])
    negative = frozenset(canonical_status(v) for v in raw["negative"])
    excluded = {canonical_status(k): str(v) for k, v in raw["excluded"].items()}
    sensitivity = frozenset(canonical_status(v) for v in raw.get("sensitivity_as_terminated", []))
    groups = [positive, negative, frozenset(excluded)]
    if sum(len(g) for g in groups) != len(frozenset().union(*groups)):
        raise ValueError("a status appears in more than one of positive, negative, excluded")
    if not sensitivity <= frozenset(excluded):
        raise ValueError("sensitivity_as_terminated must list excluded statuses only")
    return LabelRule(positive, negative, excluded, sensitivity)


@dataclass(frozen=True)
class CohortConfig:
    """Parsed cohort rule. Dates are inclusive lower bound and exclusive upper bound.

    `labels` is None only for configs that define a population without labels (test
    fixtures); the cohort-table build requires it.
    """

    version: str
    study_types: frozenset[str]
    phases: frozenset[str]
    lead_sponsor_classes: frozenset[str]
    registration_date_field: str
    registered_on_or_after: date
    registered_before: date | None
    status: str = "unknown"
    labels: LabelRule | None = None


def load_cohort_config(path: Path | None = None) -> CohortConfig:
    """Read a cohort YAML (default: configs/cohort_v1.yaml) into a CohortConfig."""
    path = path or CONFIG_DIR / "cohort_v1.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    upper = raw.get("registered_before")
    return CohortConfig(
        version=raw["version"],
        study_types=frozenset(canonical(v) for v in raw["study_type"]),
        phases=frozenset(canonical_phase(v) for v in raw["phases"]),
        lead_sponsor_classes=frozenset(canonical(v) for v in raw["lead_sponsor_class"]),
        registration_date_field=raw["registration_date_field"],
        registered_on_or_after=date.fromisoformat(str(raw["registered_on_or_after"])),
        registered_before=date.fromisoformat(str(upper)) if upper else None,
        status=str(raw.get("status", "unknown")),
        labels=parse_label_rule(raw["labels"]) if raw.get("labels") else None,
    )


def is_missing(value: object) -> bool:
    """True for every form a missing scalar takes here: None, NaN, pd.NA and NaT.

    DuckDB output gives None or NaN, but parquet tables read back with nullable dtypes
    give pd.NA; all of them must count as missing, never as the text "<NA>".
    """
    return value is None or value is pd.NA or value is pd.NaT or (isinstance(value, float) and pd.isna(value))


def canonical(value: object) -> str | None:
    """Upper-case and strip a categorical value; missing values stay None."""
    if is_missing(value):
        return None
    text = str(value).strip().upper()
    return text or None


def canonical_status(value: object) -> str | None:
    """'Active, not recruiting' -> 'ACTIVE_NOT_RECRUITING'; 'Unknown status' -> 'UNKNOWN'.

    AACT has spelled statuses both ways across releases, so labels are assigned on this
    canonical form.
    """
    if is_missing(value):
        return None
    text = re.sub(r"[^A-Z0-9]+", "_", str(value).strip().upper()).strip("_")
    return "UNKNOWN" if text == "UNKNOWN_STATUS" else (text or None)


def canonical_phase(value: object) -> str | None:
    """Map AACT phase spellings to one form: 'Phase 2/Phase 3' -> 'PHASE2/PHASE3'.

    Spaces, underscores and hyphens inside a phase are removed, and the separators
    '/', '|' and ',' between phases all become '/'. 'Early Phase 1' becomes
    'EARLYPHASE1', which simply never matches the Phase 2/3 rule.
    """
    text = canonical(value)
    if text is None:
        return None
    parts = [re.sub(r"[\s_\-]+", "", p) for p in re.split(r"[/|,]", text)]
    parts = [p for p in parts if p]
    return "/".join(parts) if parts else None


def filter_cohort(candidates: pd.DataFrame, config: CohortConfig) -> pd.DataFrame:
    """Return the rows of `candidates` that satisfy the cohort rule.

    Expects columns: study_type, phase, lead_sponsor_class and the registration date
    field named in the config. Rows with a missing registration date are excluded,
    because the window and the split cannot place them.
    """
    # Unparseable or missing dates become NaT, and NaT fails every comparison below.
    reg = pd.to_datetime(candidates[config.registration_date_field], errors="coerce")
    keep = (
        candidates["study_type"].map(canonical).isin(config.study_types)
        & candidates["phase"].map(canonical_phase).isin(config.phases)
        & candidates["lead_sponsor_class"].map(canonical).isin(config.lead_sponsor_classes)
        & (reg >= pd.Timestamp(config.registered_on_or_after))
    )
    if config.registered_before is not None:
        keep &= reg < pd.Timestamp(config.registered_before)
    return candidates.loc[keep].copy()

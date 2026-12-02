"""Model inputs: feature tables joined to labels, by role and view, behind the held-out guard.

Everything the RQ1 models read comes through this module, so two rules live in one place:

1. **Held-out guard.** Labels are read from the cohort table with a row filter on `role`
   applied inside the parquet reader, so held-out rows (and their labels) never enter
   memory. Asking for the held-out role raises `HeldOutGuardError` unless the caller
   passes `confirmatory=True`. Nothing in the development code passes it; the only
   place it may be set is the confirmatory run, after the freeze (`docs/frozen_config.md`).
2. **Columns from the dictionary.** Feature columns come from
   `load_dictionary().feature_columns(set_name)`, never from a list written here, so a
   dictionary change reaches the models without a code edit.

Which trials each loader returns:
- `train` and `validation`: RQ1-eligible trials (completed or terminated) of that band,
  latest-record features (the models are trained and selected on the latest view).
- `drift_dev` (the development preview): 2019 registrations with a resolved status
  (completed or terminated) and a row in both feature tables, so every preview
  condition scores the same trials.

`label="sensitivity"` reads `label_unknown_as_terminated` instead (unknown status counted
as terminated). It changes which trials are kept (unknown-status trials join) and their
labels; it is available for sensitivity analyses and is never used for selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from trial_termination_risk.data.cohort_table import cohort_table_path
from trial_termination_risk.data.split import load_split
from trial_termination_risk.features import build
from trial_termination_risk.features.dictionary import Dictionary, load_dictionary

HELDOUT_ROLE = "heldout"
DEVELOPMENT_ROLES = ("train", "validation", "drift_dev")
VIEWS = ("latest", "archive")
LABEL_COLUMNS = {"primary": "label", "sensitivity": "label_unknown_as_terminated"}
# Cohort-table columns carried next to the features: identity, stratifiers, labels.
META_COLUMNS = ("nct_id", "role", "registration_year", "phase", "overall_status")


class HeldOutGuardError(RuntimeError):
    """Raised when held-out labels are requested outside a confirmatory run."""


def check_roles(roles: tuple[str, ...] | list[str], confirmatory: bool = False) -> None:
    """Refuse the held-out role unless this is the confirmatory run; refuse unknown roles."""
    unknown = set(roles) - set(DEVELOPMENT_ROLES) - {HELDOUT_ROLE}
    if unknown:
        raise ValueError(f"unknown roles {sorted(unknown)}")
    if HELDOUT_ROLE in roles and not confirmatory:
        raise HeldOutGuardError(
            "held-out labels are not loaded before the confirmatory run (docs/frozen_config.md); "
            "pass confirmatory=True only in that run"
        )


def load_labels(roles: tuple[str, ...] | list[str], *, label: str = "primary", confirmatory: bool = False,
                path: Path | None = None) -> pd.DataFrame:
    """Cohort-table rows for `roles` with a non-null label, plus a `y` column (0/1 int).

    The role filter is passed to the parquet reader, so rows of other roles are never
    read. For the modeling bands only RQ1-eligible rows are kept under the primary label
    (equivalent to a non-null label there); the sensitivity label keeps unknown-status
    trials too, so it filters on its own column being non-null.
    """
    roles = tuple(roles)
    check_roles(roles, confirmatory)
    if label not in LABEL_COLUMNS:
        raise ValueError(f"label must be one of {sorted(LABEL_COLUMNS)}")
    label_col = LABEL_COLUMNS[label]
    path = path or cohort_table_path(load_split().snapshot_date)
    table = pd.read_parquet(path, columns=[*META_COLUMNS, "rq1_eligible", label_col],
                            filters=[("role", "in", list(roles))])
    # Second line of defence: the reader filter is the guard, this checks it held.
    if not confirmatory and (table["role"] == HELDOUT_ROLE).any():
        raise HeldOutGuardError("held-out rows reached memory despite the role filter")
    keep = table[label_col].notna()
    if label == "primary":
        keep &= table["rq1_eligible"] | (table["role"] == "drift_dev")
    out = table.loc[keep, list(META_COLUMNS)].copy()
    out["y"] = table.loc[keep, label_col].astype(int)
    return out.sort_values("nct_id").reset_index(drop=True)


def read_features(view: str, d: Dictionary, ids: pd.Series | None = None) -> pd.DataFrame:
    """One feature table (all dictionary columns), restricted to `ids` when given."""
    if view not in VIEWS:
        raise ValueError(f"view must be one of {VIEWS}")
    path = build.latest_path(d) if view == "latest" else build.archive_path(d)
    feats = pd.read_parquet(path)
    if ids is not None:
        feats = feats[feats["nct_id"].isin(set(ids))]
    return feats.reset_index(drop=True)


@dataclass(frozen=True)
class ModelData:
    """Features `X` (one feature set's columns), labels `y` and per-trial `meta`, row-aligned."""

    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame
    role: str
    view: str
    set_name: str
    feature_version: str

    def __len__(self) -> int:
        return len(self.y)


def assemble(labels: pd.DataFrame, feats: pd.DataFrame, columns: list[str], role: str, view: str,
             set_name: str, feature_version: str) -> ModelData:
    """Inner-join labels to features on nct_id, in nct_id order, and split X / y / meta.

    Joined on the index rather than with `merge`, because some names exist on both sides
    (the cohort table's latest-record `phase` and the `phase` feature, which in the
    archive view can differ); each side keeps its own columns.
    """
    lab = labels.set_index("nct_id")
    fea = feats.set_index("nct_id")[columns]
    if lab.index.duplicated().any() or fea.index.duplicated().any():
        raise ValueError("duplicate nct_id in labels or features")
    ids = lab.index.intersection(fea.index).sort_values()
    meta = lab.loc[ids].reset_index()[list(META_COLUMNS)]
    return ModelData(X=fea.loc[ids].reset_index(drop=True), y=lab.loc[ids, "y"].reset_index(drop=True).rename("y"),
                     meta=meta, role=role, view=view, set_name=set_name, feature_version=feature_version)


def load_band(role: str, set_name: str, *, label: str = "primary", d: Dictionary | None = None) -> ModelData:
    """Train or validation trials on the latest view, with one feature set's columns."""
    if role not in ("train", "validation"):
        raise ValueError("load_band serves train and validation; the preview uses load_preview")
    d = d or load_dictionary()
    labels = load_labels([role], label=label)
    feats = read_features("latest", d, labels["nct_id"])
    data = assemble(labels, feats, d.feature_columns(set_name), role, "latest", set_name, d.version)
    if len(data) != len(labels):
        raise ValueError(f"{len(labels) - len(data)} {role} trials have no latest-view feature row")
    return data


def preview_ids(d: Dictionary | None = None, *, label: str = "primary") -> pd.Series:
    """Resolved drift_dev trials present in both feature tables: the preview's fixed trial set."""
    d = d or load_dictionary()
    labels = load_labels(["drift_dev"], label=label)
    ids = set(labels["nct_id"])
    for view in VIEWS:
        ids &= set(read_features(view, d, labels["nct_id"])["nct_id"])
    return pd.Series(sorted(ids), name="nct_id", dtype="string")


def load_preview(view: str, set_name: str, *, label: str = "primary", d: Dictionary | None = None) -> ModelData:
    """Resolved drift_dev trials in both views, scored here on `view` with one feature set."""
    d = d or load_dictionary()
    ids = preview_ids(d, label=label)
    labels = load_labels(["drift_dev"], label=label)
    labels = labels[labels["nct_id"].isin(set(ids))]
    feats = read_features(view, d, ids)
    return assemble(labels, feats, d.feature_columns(set_name), "drift_dev", view, set_name, d.version)

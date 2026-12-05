"""Exploratory analyses around the selected models: library check, leakage-gap decomposition, honest-set comparison.

All three run on the validation band (latest record) once selection is made, and are
reported in `docs/model_dev_results.md`; none of them changes what is selected.

1. **Library check** (rule written 2026-12-05, before any XGBoost result). XGBoost is the
   primary library; LightGBM is a reference. For `full` and `honest`, the validation AUPRC
   difference XGBoost minus LightGBM (each library's selected config, seed 0, same
   trials) with a paired bootstrap 95% CI, and the 5-seed means of both libraries with
   their difference. The check is **triggered** only if all four hold: XGBoost is worse,
   the paired CI excludes zero, the seed means agree in direction, and the seed-mean gap
   is at least 0.01 AUPRC. A trigger switches nothing: it calls for a comparability check
   of the setup and a decision outside the code.
2. **Leakage-gap decomposition.** The selected XGBoost `full` config is refit with its
   hyperparameters fixed (including the number of rounds; no new search), once per
   removed group: enrollment on its own (enrollment and enrollment type), then, one at a
   time, the columns of each other dictionary group that are in `full` but not in
   `honest`. Groups come from the dictionary (`decomposition_groups`); no column is
   listed here. Each reduced model is scored on validation here and its leakage gap is
   computed in the development preview. Contributions are not additive, and correlated
   features can stand in for a removed group.
3. **Honest-set comparison.** The selected XGBoost `honest` and `honest_plus_ta` models on
   the same validation trials, with paired bootstrap CIs on the AUPRC, AUROC and Brier
   differences. Reported only; the sets don't change.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from trial_termination_risk.features.dictionary import Dictionary
from trial_termination_risk.models import metrics
from trial_termination_risk.models.data import ModelData

# --------------------------------------------------------------------------- library check

LIBRARY_CHECK_SETS = ("full", "honest")
LIBRARY_CHECK_MIN_SEED_GAP = 0.01  # AUPRC
LIBRARY_CHECK_RULE_DATE = "2026-12-05"
_EPS = 1e-12


def library_check_conditions(diff: float, ci_low: float, ci_high: float, seed_mean_diff: float) -> dict[str, bool]:
    """The four trigger conditions, each on its own, for XGBoost minus LightGBM AUPRC differences.

    - `xgb_worse`: the seed-0 difference is below zero;
    - `ci_excludes_zero`: the paired 95% CI lies wholly on one side of zero;
    - `seed_means_agree`: the 5-seed mean difference has the same sign as the seed-0 one;
    - `seed_gap_at_least_min`: the 5-seed mean difference is at least 0.01 in size.
    """
    return {
        "xgb_worse": diff < 0,
        "ci_excludes_zero": ci_high < 0 or ci_low > 0,
        "seed_means_agree": bool(np.sign(seed_mean_diff) == np.sign(diff) and seed_mean_diff != 0),
        "seed_gap_at_least_min": abs(seed_mean_diff) >= LIBRARY_CHECK_MIN_SEED_GAP - _EPS,
    }


def library_check_triggered(conditions: dict[str, bool]) -> bool:
    return all(conditions.values())


def library_check(y, p_xgb, p_lgbm, xgb_seed_auprc, lgbm_seed_auprc) -> dict:
    """The check for one feature set. `p_*` are seed-0 validation scores on the same trials."""
    gap = metrics.paired_bootstrap_gap(y, p_xgb, p_lgbm)["auprc"]
    xgb_mean, lgbm_mean = float(np.mean(xgb_seed_auprc)), float(np.mean(lgbm_seed_auprc))
    conditions = library_check_conditions(gap["gap"], gap["low"], gap["high"], xgb_mean - lgbm_mean)
    return {
        "auprc_xgb_seed0": metrics.auprc(y, p_xgb),
        "auprc_lgbm_seed0": metrics.auprc(y, p_lgbm),
        "diff_xgb_minus_lgbm": gap["gap"],
        "diff_ci95": [gap["low"], gap["high"]],
        "seed_mean_xgb": xgb_mean,
        "seed_mean_lgbm": lgbm_mean,
        "seed_mean_diff_xgb_minus_lgbm": xgb_mean - lgbm_mean,
        "conditions": conditions,
        "triggered": library_check_triggered(conditions),
    }


# -------------------------------------------------------------------------- decomposition

# Enrollment is removed on its own first: it carried the largest share of the full
# model's gain in the first model step. The two features are named; their columns come
# from the dictionary.
ENROLLMENT_FEATURES = ("enrollment", "enrollment_type")
DECOMPOSITION_BASE = "full"
DECOMPOSITION_REFERENCE = "honest"


@dataclass(frozen=True)
class DecompositionGroup:
    """Columns removed together from `full` for one reduced model.

    `dictionary_group` is the feature group they come from. `kept_in_full` counts the
    columns of that dictionary group that stay (they are in `honest`). `in_other_sets`
    names the honest variants that contain any removed column (collaborator classes,
    therapeutic area), which matters when reading the group as "beyond the honest sets".
    """

    key: str
    dictionary_group: str
    features: tuple[str, ...]
    columns: tuple[str, ...]
    kept_in_full: int
    in_other_sets: tuple[str, ...]


def decomposition_groups(d: Dictionary, base: str = DECOMPOSITION_BASE,
                         reference: str = DECOMPOSITION_REFERENCE) -> list[DecompositionGroup]:
    """Enrollment, then each dictionary group's columns that are in `base` but not in `reference`.

    Groups follow the dictionary's feature order; a group with no such column is skipped.
    """
    base_cols, ref_cols = set(d.feature_columns(base)), set(d.feature_columns(reference))
    others = [s for s in d.set_names if s not in (base, reference)]
    other_cols = {s: set(d.feature_columns(s)) for s in others}

    def make(key: str, group: str, feats: list) -> DecompositionGroup:
        cols = tuple(c for f in feats for c in f.columns if c in base_cols and c not in ref_cols)
        kept = sum(1 for f in d.by_group(group) for c in f.columns if c in ref_cols and c in base_cols)
        in_sets = tuple(s for s in others if other_cols[s] & set(cols))
        return DecompositionGroup(key, group, tuple(f.name for f in feats if set(f.columns) & set(cols)),
                                  cols, kept, in_sets)

    enrollment = [d.feature(n) for n in ENROLLMENT_FEATURES]
    groups_of = {f.group for f in enrollment}
    if len(groups_of) != 1:
        raise ValueError(f"enrollment features span groups {sorted(groups_of)}")
    out = [make("enrollment", groups_of.pop(), enrollment)]
    if set(out[0].columns) != {c for f in enrollment for c in f.columns}:
        raise ValueError("an enrollment column is in the reference set or missing from the base set")
    seen: list[str] = []
    for f in d.features:
        if f.group not in seen:
            seen.append(f.group)
    for group in seen:
        feats = [f for f in d.by_group(group) if f.name not in ENROLLMENT_FEATURES]
        g = make(group if group != out[0].dictionary_group else f"{group}_rest", group, feats)
        if g.columns:
            out.append(g)
    return out


def reduced(data: ModelData, group: DecompositionGroup) -> ModelData:
    """The same trials with one group's columns removed."""
    return dataclasses.replace(data, X=data.X.drop(columns=list(group.columns)))


# ------------------------------------------------------------------- honest-set comparison

HONEST_COMPARISON = ("honest_plus_ta", "honest")
HONEST_COMPARISON_METRICS = ("auprc", "auroc", "brier")


def same_trials(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Two validation score tables must hold the same trials, in order, with the same labels."""
    if len(a) != len(b) or (a["nct_id"].to_numpy() != b["nct_id"].to_numpy()).any():
        raise ValueError("score tables hold different trials")
    if (a["y"].to_numpy() != b["y"].to_numpy()).any():
        raise ValueError("score tables have different labels for the same trials")


def paired_comparison(a: pd.DataFrame, b: pd.DataFrame, names=HONEST_COMPARISON_METRICS) -> dict:
    """Metric(a) - metric(b) on the same validation trials, with paired bootstrap CIs."""
    same_trials(a, b)
    gaps = metrics.paired_bootstrap_gap(a["y"].to_numpy(), a["p"].to_numpy(), b["p"].to_numpy())
    return {m: gaps[m] for m in names}

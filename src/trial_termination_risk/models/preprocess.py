"""Turn feature-table columns into model inputs, with every learned transform fitted on train only.

Two encodings, one for logistic regression and one shared by both tree libraries:

- **Logistic regression** (`LinearPreprocessor`), a scikit-learn `ColumnTransformer`
  fitted on the train band and then only applied:
  - category features: one-hot over the levels seen in train; a level first seen in
    validation or the archive view encodes as all zeros (`handle_unknown="ignore"`);
  - boolean and multi-hot columns: 0/1 as they are (their missing rule is `zero`, so
    they hold no nulls);
  - integer features (all counts or day spans: arms, criteria counts, enrollment,
    sites, countries, planned duration, outcome counts, collaborators, sponsor
    history counts): `log1p` (approved 2026-12-05; they are right-skewed, e.g.
    enrollment's p99 is about 9 times its mean), then median imputation with a missing
    indicator for each column that has nulls in train, then standard scaling;
  - float features (ages, the sponsor termination rate): median imputation with
    indicators, then scaling, no log.
  Which column gets which treatment follows the dictionary's `type`, so no column is
  listed here.
- **Gradient boosting** (`tree_frame`), one frame builder for XGBoost (the primary
  library) and LightGBM (a reference), so a difference between the libraries can't come
  from their inputs. Both handle nulls natively, so numbers stay as floats with NaN;
  category features become pandas categoricals whose categories are the dictionary's
  allowed values (fixed, not learned), so train, validation and the archive view share
  one code for each level, and an unexpected value becomes NaN. XGBoost reads these
  with `enable_categorical=True`, LightGBM reads the pandas categorical directly.

**Negative planned durations** (`apply_duration_rule`, approved 2026-12-05): a planned
duration below zero (primary completion before start) is a data-entry error with no
meaningful size, so it is set to null and handled as missing by every family. Counted
when this was written: none in train (14,497 trials) or validation (3,283), latest view,
and none in drift_dev in either view (1,812 latest, 1,808 archive), so the rule changes
nothing today; it guards later rebuilds. The training run counts it again and records
the count. Clip-plus-flag was the alternative; a flag column that is constant in train
carries nothing to learn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from trial_termination_risk.features.dictionary import Dictionary

DURATION_COLUMN = "planned_duration_days"
KINDS = ("category", "binary", "count", "continuous")


def apply_duration_rule(X: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Set negative planned durations to null. Returns the frame (copied) and how many were set."""
    if DURATION_COLUMN not in X:
        return X, 0
    durations = pd.to_numeric(X[DURATION_COLUMN])
    negative = (durations < 0).fillna(False)
    n = int(negative.sum())
    if n == 0:
        return X, 0
    out = X.copy()
    out[DURATION_COLUMN] = durations.mask(negative)
    return out, n


def column_kinds(columns: list[str], d: Dictionary) -> dict[str, list[str]]:
    """Group columns by how they are encoded, from each column's dictionary type."""
    by_column = d.column_feature()
    kinds: dict[str, list[str]] = {k: [] for k in KINDS}
    for c in columns:
        t = by_column[c].type
        kind = {"category": "category", "multi_hot": "binary", "boolean": "binary",
                "integer": "count", "float": "continuous"}[t]
        kinds[kind].append(c)
    return kinds


def to_plain(X: pd.DataFrame, kinds: dict[str, list[str]]) -> pd.DataFrame:
    """Nullable pandas dtypes to plain ones scikit-learn accepts: floats with NaN, object strings."""
    out = pd.DataFrame(index=X.index)
    for c in X.columns:
        if c in kinds["category"]:
            out[c] = X[c].astype(object).where(X[c].notna(), None)
        else:
            out[c] = pd.to_numeric(X[c].astype("Float64")).astype(float)
    return out


def _check_counts(X: pd.DataFrame) -> pd.DataFrame:
    """log1p needs non-negative input; a negative count means a builder bug, so fail loudly."""
    values = np.asarray(X, dtype=float)
    if np.nanmin(values, initial=0.0) < 0:
        raise ValueError("negative value in a count column; apply_duration_rule first or check the builder")
    return np.log1p(values)


class LinearPreprocessor:
    """Fit-on-train encoder for logistic regression (see the module docstring for the steps)."""

    def __init__(self, columns: list[str], d: Dictionary):
        self.columns = list(columns)
        self.kinds = column_kinds(self.columns, d)
        parts = []
        if self.kinds["category"]:
            parts.append(("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                          self.kinds["category"]))
        if self.kinds["binary"]:
            parts.append(("binary", "passthrough", self.kinds["binary"]))
        if self.kinds["count"]:
            parts.append(("count", Pipeline([
                ("log1p", FunctionTransformer(_check_counts, feature_names_out="one-to-one")),
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), self.kinds["count"]))
        if self.kinds["continuous"]:
            parts.append(("continuous", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]), self.kinds["continuous"]))
        self.transformer = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=True)
        self.fitted = False

    def fit(self, X_train: pd.DataFrame) -> "LinearPreprocessor":
        X_train, _ = apply_duration_rule(X_train[self.columns])
        self.transformer.fit(to_plain(X_train, self.kinds))
        self.fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("fit on train first")
        X, _ = apply_duration_rule(X[self.columns])
        return self.transformer.transform(to_plain(X, self.kinds))

    def feature_names(self) -> list[str]:
        return list(self.transformer.get_feature_names_out())


def tree_frame(X: pd.DataFrame, d: Dictionary) -> pd.DataFrame:
    """Gradient-boosting input (XGBoost and LightGBM): dictionary-level categoricals, floats with NaN.

    Nothing here is learned from data, so the same call serves train, validation and both
    views; the duration rule is applied first.
    """
    X, _ = apply_duration_rule(X)
    by_column = d.column_feature()
    out = pd.DataFrame(index=X.index)
    for c in X.columns:
        f = by_column[c]
        if f.type == "category":
            levels = list(f.values)
            values = X[c].astype(object).where(X[c].notna() & X[c].isin(levels), None)
            out[c] = pd.Categorical(values, categories=levels)
        else:
            out[c] = pd.to_numeric(X[c].astype("Float64")).astype(float)
    return out

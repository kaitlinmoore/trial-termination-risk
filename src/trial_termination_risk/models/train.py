"""Train the RQ1 model families on the train band and score each candidate on validation.

Usage:
    uv run python -m trial_termination_risk.models.train            # every feature set
    uv run python -m trial_termination_risk.models.train --sets honest

One command runs the whole validation stage: the search below for every feature set,
selection, seed refits and the exploratory analyses (`select.py`), `configs/models_v2.yaml`
and the generated `docs/model_dev_results.md`. Nothing here reads held-out labels or
scores a held-out trial: train and validation come from `data.load_band`, behind the
held-out guard.

**Primary library** (settled 2026-12-05): XGBoost, for every feature set. It is the
library of the two closest published termination models (Elkin and Zhu 2021; Kavalci and
Hartshorn 2023), so the published-style condition follows them more closely. The other
families are **reference results**: run, reported and saved, never selected and never
used downstream.

Families (one run per feature set and family; a run holds that family's whole search):
- **base_rate**: every trial gets the train prevalence. The floor every model must beat.
- **logreg**: L2 logistic regression on `preprocess.LinearPreprocessor` output, over the
  C grid in `LOGREG_GRID`. lbfgs is deterministic, so it has no seed variance.
- **xgb** (primary): XGBoost (CPU build, `tree_method="hist"`, `enable_categorical=True`)
  on `preprocess.tree_frame` output, `N_TREE_CANDIDATES` configs drawn at random (fixed
  seed) from `XGB_SPACE`.
- **lgbm** (reference): LightGBM (CPU) on the same `tree_frame` output and the same
  number of draws from `LGBM_SPACE`.
  For both tree libraries the number of boosting rounds is set by early stopping on log
  loss, fitting on train years before the last and stopping on the last train year
  (2014); the model is then refit on the whole train band with that many rounds.
  Validation is never used inside a fit. The two spaces have the same shape (six
  parameters, 4 x 3 x 3 x 3 x 3 x 3 = 972 points) and the draws use the same seed, so
  candidate i of each library sits at the same grid position.

Every candidate is scored on validation; the run keeps the candidate table and saves the
best candidate (by the selection rule) with its transforms, its validation scores and a
`run.json` (config, feature set and columns, data versions, seed, package versions, git
commit) under `DATA_DIR/models/<run_id>/`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from trial_termination_risk.data.cohort import load_cohort_config
from trial_termination_risk.data.split import load_split
from trial_termination_risk.features.dictionary import Dictionary, load_dictionary
from trial_termination_risk.models import metrics
from trial_termination_risk.models.data import ModelData, load_band
from trial_termination_risk.models.preprocess import LinearPreprocessor, apply_duration_rule, tree_frame
from trial_termination_risk.paths import REPO_ROOT, data_dir

FAMILIES = ("base_rate", "logreg", "lgbm", "xgb")
PRIMARY_FAMILY = "xgb"
REFERENCE_FAMILIES = ("lgbm", "logreg", "base_rate")
TREE_FAMILIES = ("xgb", "lgbm")
FAMILY_LABELS = {"xgb": "XGBoost", "lgbm": "LightGBM", "logreg": "logistic regression", "base_rate": "base rate"}
SEARCH_SEED = 0
SEEDS = (0, 1, 2, 3, 4)
LOGREG_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
LOGREG_MAX_ITER = 5000
# Search budget (settled 2026-12-05): 24 random draws per tree library, 9 C values.
N_TREE_CANDIDATES = 24
TREE_MAX_ROUNDS = 3000
TREE_EARLY_STOPPING = 100
TREE_THREADS = 4  # fixed: boosting results can depend on the thread count
# LightGBM search space (reference library): capacity (leaves, minimum leaf size),
# learning rate, row and column subsampling, L2. 24 random draws of 972 combinations.
LGBM_SPACE = {
    "num_leaves": (7, 15, 31, 63),
    "learning_rate": (0.02, 0.05, 0.1),
    "min_child_samples": (20, 50, 100),
    "colsample_bytree": (0.6, 0.8, 1.0),
    "subsample": (0.7, 0.85, 1.0),
    "reg_lambda": (0.0, 1.0, 10.0),
}
# XGBoost search space, translated from LGBM_SPACE to the same breadth:
# - max_depth 3-6 for num_leaves 7-63: XGBoost grows depth-wise, so depth d allows up to
#   2^d leaves (8, 16, 32, 64), the nearest match to LightGBM's leaf caps;
# - learning rate, column and row subsampling and L2 as in LightGBM (same meaning);
# - min_child_weight 2, 5, 10 for min_child_samples 20, 50, 100: XGBoost's minimum is a
#   sum of hessians, p(1 - p) per trial, about 0.11 at the train prevalence (0.126), so
#   20, 50 and 100 trials are about 2, 5.5 and 11.
XGB_SPACE = {
    "max_depth": (3, 4, 5, 6),
    "learning_rate": (0.02, 0.05, 0.1),
    "min_child_weight": (2, 5, 10),
    "colsample_bytree": (0.6, 0.8, 1.0),
    "subsample": (0.7, 0.85, 1.0),
    "reg_lambda": (0.0, 1.0, 10.0),
}
SPACES = {"xgb": XGB_SPACE, "lgbm": LGBM_SPACE}
# Selection rule (metric settled 2026-12-01, margin 2026-12-05): highest validation AUPRC;
# every candidate whose AUPRC is within TIE_MARGIN of the best (absolute difference, not
# rounding) counts as tied, and the lowest Brier score among the tied wins.
TIE_MARGIN = 0.001
# Float tolerance on the margin, so a difference that is 0.001 in decimal isn't lost to
# binary rounding (0.3012 - 0.3002 is 0.0010000000000000009 in floating point).
TIE_EPS = 1e-12
PACKAGE_MODULE = "trial_termination_risk.models.train"


def models_dir() -> Path:
    return data_dir() / "models"


# ---------------------------------------------------------------------------- models


@dataclass
class FittedModel:
    """A fitted candidate with everything needed to score new rows of the same feature set."""

    family: str
    set_name: str
    columns: list[str]
    params: dict
    seed: int
    feature_version: str
    estimator: object = None
    preprocessor: LinearPreprocessor | None = None
    base_rate: float | None = None

    def predict(self, X: pd.DataFrame, d: Dictionary) -> np.ndarray:
        """Probability of termination for each row of `X` (feature-table columns)."""
        if d.version != self.feature_version:
            raise ValueError(f"model built on {self.feature_version}, dictionary is {d.version}")
        X = X[self.columns]
        if self.family == "base_rate":
            return np.full(len(X), self.base_rate, dtype=float)
        if self.family == "logreg":
            return self.estimator.predict_proba(self.preprocessor.transform(X))[:, 1]
        if self.family in TREE_FAMILIES:
            return self.estimator.predict_proba(tree_frame(X, d))[:, 1]
        raise ValueError(f"unknown family {self.family}")


def fit_base_rate(train: ModelData) -> FittedModel:
    return FittedModel("base_rate", train.set_name, list(train.X.columns), {}, SEARCH_SEED,
                       train.feature_version, base_rate=float(train.y.mean()))


def fit_logreg(train: ModelData, d: Dictionary, C: float, pre: LinearPreprocessor | None = None) -> FittedModel:
    """L2 logistic regression; `pre` lets the C grid share one train-fitted preprocessor."""
    pre = pre or LinearPreprocessor(list(train.X.columns), d).fit(train.X)
    est = LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", max_iter=LOGREG_MAX_ITER)
    est.fit(pre.transform(train.X), train.y.to_numpy())
    return FittedModel("logreg", train.set_name, list(train.X.columns), {"C": C}, SEARCH_SEED,
                       train.feature_version, estimator=est, preprocessor=pre)


def lgbm_params(config: dict, seed: int) -> dict:
    params = dict(config)
    params.update(objective="binary", random_state=seed, n_jobs=TREE_THREADS, deterministic=True,
                  force_row_wise=True, verbose=-1)
    if params.get("subsample", 1.0) < 1.0:
        params["subsample_freq"] = 1
    return params


def xgb_params(config: dict, seed: int) -> dict:
    """XGBoost settings around a searched config: CPU hist, native categoricals, fixed threads.

    `max_cat_to_onehot` is left at its default; categories are split by XGBoost's own
    partition search, as LightGBM's are by its own.
    """
    params = dict(config)
    params.update(objective="binary:logistic", tree_method="hist", enable_categorical=True, device="cpu",
                  random_state=seed, n_jobs=TREE_THREADS, eval_metric="logloss", verbosity=0)
    return params


def inner_split(train: ModelData) -> tuple[np.ndarray, np.ndarray]:
    """Early-stopping split inside train: the last train registration year stops, the rest fits."""
    years = train.meta["registration_year"].to_numpy()
    stop = years == years.max()
    return ~stop, stop


def fit_lgbm(train: ModelData, d: Dictionary, config: dict, seed: int, rounds: int | None = None) -> FittedModel:
    """Early stopping on the last train year sets the rounds; then refit on all of train.

    `rounds` given: skip early stopping and fit that many rounds (a fixed-config refit).
    """
    X = tree_frame(train.X, d)
    y = train.y.to_numpy()
    if rounds is None:
        fit_rows, stop_rows = inner_split(train)
        probe = lgb.LGBMClassifier(n_estimators=TREE_MAX_ROUNDS, **lgbm_params(config, seed))
        probe.fit(X[fit_rows], y[fit_rows], eval_X=(X[stop_rows],), eval_y=(y[stop_rows],),
                  eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(TREE_EARLY_STOPPING, first_metric_only=True, verbose=False)])
        # LightGBM's best_iteration_ is a count of rounds (1-based).
        rounds = max(int(probe.best_iteration_ or TREE_MAX_ROUNDS), 1)
    est = lgb.LGBMClassifier(n_estimators=rounds, **lgbm_params(config, seed))
    est.fit(X, y)
    params = {**config, "n_estimators": rounds}
    return FittedModel("lgbm", train.set_name, list(train.X.columns), params, seed, train.feature_version,
                       estimator=est)


def fit_xgb(train: ModelData, d: Dictionary, config: dict, seed: int, rounds: int | None = None) -> FittedModel:
    """XGBoost with the same procedure as `fit_lgbm`: early stopping inside train, then refit on all train.

    `rounds` given: skip early stopping and fit that many rounds (a fixed-config refit).
    """
    X = tree_frame(train.X, d)
    y = train.y.to_numpy()
    if rounds is None:
        fit_rows, stop_rows = inner_split(train)
        probe = xgb.XGBClassifier(n_estimators=TREE_MAX_ROUNDS, early_stopping_rounds=TREE_EARLY_STOPPING,
                                  **xgb_params(config, seed))
        probe.fit(X[fit_rows], y[fit_rows], eval_set=[(X[stop_rows], y[stop_rows])], verbose=False)
        # XGBoost's best_iteration is a 0-based index, so the round count is one more.
        rounds = max(int(probe.best_iteration) + 1, 1)
    est = xgb.XGBClassifier(n_estimators=rounds, **xgb_params(config, seed))
    est.fit(X, y, verbose=False)
    params = {**config, "n_estimators": rounds}
    return FittedModel("xgb", train.set_name, list(train.X.columns), params, seed, train.feature_version,
                       estimator=est)


TREE_FITS = {"lgbm": fit_lgbm, "xgb": fit_xgb}


def tree_candidates(family: str, n: int = N_TREE_CANDIDATES, seed: int = SEARCH_SEED) -> list[dict]:
    """`n` distinct configs drawn without replacement from a library's full grid, in a fixed order.

    Both spaces have the same shape, so the same seed picks the same grid positions in each.
    """
    space = SPACES[family]
    keys = list(space)
    grid = list(itertools.product(*(space[k] for k in keys)))
    picks = np.random.default_rng(seed).choice(len(grid), size=min(n, len(grid)), replace=False)
    return [{k: v for k, v in zip(keys, grid[i])} for i in picks]


# ------------------------------------------------------------------------- selection


def tied_with_best(auprc) -> np.ndarray:
    """Mask of candidates whose AUPRC is within TIE_MARGIN of the best (absolute difference)."""
    a = np.asarray(auprc, dtype=float)
    return (a.max() - a) <= TIE_MARGIN + TIE_EPS


def best_candidate(table: pd.DataFrame) -> int:
    """Row position of the candidate the selection rule picks.

    Highest AUPRC; every candidate within TIE_MARGIN of it is tied; the lowest Brier among
    the tied wins (a further exact tie goes to the earlier row, which is deterministic).
    """
    tied = np.flatnonzero(tied_with_best(table["auprc"]))
    brier = table["brier"].to_numpy(dtype=float)[tied]
    return int(tied[int(np.argmin(brier))])


# ----------------------------------------------------------------------------- runs


def git_commit() -> dict:
    """HEAD, and whether code or inputs differ from it (`dirty`).

    `dirty` looks at tracked and untracked files under src/ and configs/ plus the
    dependency files, leaving out the outputs the model step writes itself
    (`configs/models_v1.yaml`, `configs/models_v2.yaml`, generated docs), which differ
    from HEAD by design.
    """
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    changed = run("status", "--porcelain", "--", "src", "configs", "pyproject.toml", "uv.lock",
                  ":(exclude)configs/models_v1.yaml", ":(exclude)configs/models_v2.yaml")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(changed)}


def data_versions(d: Dictionary) -> dict:
    split = load_split()
    return {"feature_version": d.version, "feature_view": "latest", "snapshot_date": split.snapshot_date,
            "split_version": split.version, "cohort_version": load_cohort_config().version}


def environment() -> dict:
    return {"python": platform.python_version(), "xgboost": xgb.__version__, "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}


@dataclass
class Run:
    """One feature set and family: its candidates on validation and the best one, fitted."""

    run_id: str
    set_name: str
    family: str
    seed: int
    candidates: pd.DataFrame
    model: FittedModel
    val_scores: pd.DataFrame
    record: dict = field(default_factory=dict)

    @property
    def best(self) -> pd.Series:
        return self.candidates.iloc[best_candidate(self.candidates)]


def score(model: FittedModel, data: ModelData, d: Dictionary) -> tuple[np.ndarray, dict]:
    p = model.predict(data.X, d)
    return p, metrics.point_metrics(data.y.to_numpy(), p)


def run_family(family: str, train: ModelData, val: ModelData, d: Dictionary, batch: str,
               seed: int = SEARCH_SEED, configs: list[dict] | None = None, tag: str = "",
               rounds: int | None = None) -> Run:
    """Fit every candidate of one family, score each on validation, keep the best.

    For a tree library, `configs` replaces the random draws (seed refits and fixed-config
    refits pass one config) and `rounds` fixes the number of boosting rounds instead of
    early stopping.
    """
    fitted: list[FittedModel] = []
    if family == "base_rate":
        fitted = [fit_base_rate(train)]
    elif family == "logreg":
        pre = LinearPreprocessor(list(train.X.columns), d).fit(train.X)
        fitted = [fit_logreg(train, d, C, pre) for C in LOGREG_GRID]
    elif family in TREE_FAMILIES:
        fit = TREE_FITS[family]
        fitted = [fit(train, d, cfg, seed, rounds) for cfg in (configs or tree_candidates(family))]
    else:
        raise ValueError(family)
    rows, scores = [], []
    for i, m in enumerate(fitted):
        p, pm = score(m, val, d)
        rows.append({"candidate": i, **{f"param_{k}": v for k, v in m.params.items()}, **pm})
        scores.append(p)
    table = pd.DataFrame(rows)
    pick = best_candidate(table)
    run_id = f"{batch}_{train.set_name}_{family}{tag}"
    val_scores = pd.DataFrame({"nct_id": val.meta["nct_id"].to_numpy(), "y": val.y.to_numpy(),
                               "p": scores[pick]})
    model = fitted[pick]
    return Run(run_id, train.set_name, family, seed, table, model, val_scores)


def save_run(run: Run, train: ModelData, d: Dictionary, extra: dict | None = None) -> Path:
    """Write the run folder: run.json, candidates.csv, validation_scores.parquet, model.joblib."""
    if type(run.model).__module__ != PACKAGE_MODULE:
        raise RuntimeError(f"model class lives in {type(run.model).__module__!r}; it must be pickled from "
                           f"{PACKAGE_MODULE} so other scripts can load it")
    folder = models_dir() / run.run_id
    folder.mkdir(parents=True, exist_ok=True)
    _, n_neg_duration = apply_duration_rule(train.X)
    record = {
        "run_id": run.run_id,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "feature_set": run.set_name,
        "family": run.family,
        "seed": run.seed,
        "selected_params": run.model.params,
        "columns": run.model.columns,
        "n_train": len(train),
        "train_prevalence": float(train.y.mean()),
        "negative_durations_set_null_train": n_neg_duration,
        "role": "primary" if run.family == PRIMARY_FAMILY else "reference",
        "search": search_space(run.family),
        "selection_within_family": f"highest validation AUPRC; candidates within {TIE_MARGIN} (absolute) "
                                   "of the best are tied; lowest Brier among the tied",
        "data": data_versions(d),
        "environment": environment(),
        "git": git_commit(),
        **(extra or {}),
    }
    run.record = record
    (folder / "run.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    run.candidates.to_csv(folder / "candidates.csv", index=False)
    run.val_scores.to_parquet(folder / "validation_scores.parquet", index=False)
    joblib.dump(run.model, folder / "model.joblib")
    return folder


def load_model(run_id: str) -> FittedModel:
    return joblib.load(models_dir() / run_id / "model.joblib")


def search_space(family: str) -> dict:
    if family == "logreg":
        return {"penalty": "l2", "C": list(LOGREG_GRID), "solver": "lbfgs", "max_iter": LOGREG_MAX_ITER}
    if family in TREE_FAMILIES:
        fixed = ({"objective": "binary:logistic", "tree_method": "hist", "enable_categorical": True,
                  "device": "cpu"} if family == "xgb" else
                 {"objective": "binary", "deterministic": True, "force_row_wise": True,
                  "subsample_freq": "1 when subsample < 1"})
        return {"library": FAMILY_LABELS[family], "space": {k: list(v) for k, v in SPACES[family].items()},
                "n_candidates": N_TREE_CANDIDATES, "draw_seed": SEARCH_SEED, "max_rounds": TREE_MAX_ROUNDS,
                "early_stopping_rounds": TREE_EARLY_STOPPING, "early_stopping_metric": "log loss",
                "early_stopping_split": "fit on train years before the last, stop on the last train year; "
                                        "then refit on all train with the rounds found",
                "threads": TREE_THREADS, "fixed_settings": fixed,
                "inputs": "preprocess.tree_frame: dictionary-level categoricals, numbers as floats with NaN"}
    return {}


def main() -> None:
    from trial_termination_risk.models import select  # selection and reporting, after training

    parser = argparse.ArgumentParser(description="Train, select and report the RQ1 models on validation.")
    parser.add_argument("--sets", nargs="*", help="feature sets (default: every set in the dictionary)")
    args = parser.parse_args()
    d = load_dictionary()
    sets = args.sets or list(d.set_names)
    batch = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    results = {}
    for set_name in sets:
        train, val = load_band("train", set_name, d=d), load_band("validation", set_name, d=d)
        print(f"{set_name}: {len(train.X.columns)} columns, train {len(train)}, validation {len(val)}", flush=True)
        runs = {}
        for family in (PRIMARY_FAMILY, *REFERENCE_FAMILIES):
            run = run_family(family, train, val, d, batch)
            save_run(run, train, d)
            runs[family] = run
            b = run.best
            print(f"  {family:9s} AUPRC {b['auprc']:.4f}  Brier {b['brier']:.4f}  AUROC {b['auroc']:.4f}  "
                  f"({run.run_id})", flush=True)
        results[set_name] = (train, val, runs)
    select.select_and_report(results, d, batch)


if __name__ == "__main__":
    # Run through the package module, not this `__main__` copy: saved models are pickled
    # by class path, and a `__main__.FittedModel` could not be loaded by another script.
    from trial_termination_risk.models.train import main as package_main

    package_main()

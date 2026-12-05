"""Tests for the RQ1 model step: held-out guard, preprocessing fit, metrics, selection, analyses, preview, reproducibility.

Everything here runs on synthetic data built from the committed feature dictionary, so
the tests pass on a fresh clone with DATA_DIR unset.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from trial_termination_risk.features.dictionary import load_dictionary
from trial_termination_risk.models import analyses as an
from trial_termination_risk.models import metrics as M
from trial_termination_risk.models import train as tr
from trial_termination_risk.models.data import (
    HeldOutGuardError,
    ModelData,
    assemble,
    check_roles,
    load_labels,
)
from trial_termination_risk.models.preprocess import (
    LinearPreprocessor,
    apply_duration_rule,
    column_kinds,
    tree_frame,
)
from trial_termination_risk.models.preview import (
    LIBRARIES,
    SelectionNotFixed,
    check_paired,
    check_selection,
    leakage_gap_difference,
    run_ids,
)
from trial_termination_risk.paths import DOCS_DIR, REPO_ROOT

D = load_dictionary()


# ----------------------------------------------------------------------------- helpers


def synthetic_features(n: int, set_name: str = "full", seed: int = 0) -> pd.DataFrame:
    """Random rows in the feature tables' dtypes for one set's columns, with some nulls."""
    rng = np.random.default_rng(seed)
    cols = D.feature_columns(set_name)
    by_col = D.column_feature()
    out = {}
    for c in cols:
        f = by_col[c]
        if f.type == "category":
            levels = [v for v in f.values if v != "MISSING"]
            out[c] = pd.array(rng.choice(levels, n), dtype="string")
        elif f.type in ("multi_hot", "boolean"):
            out[c] = pd.array(rng.random(n) < 0.3, dtype="boolean")
        elif f.type == "integer":
            vals = pd.array(rng.poisson(20, n), dtype="Int64")
            if f.missing in ("null", "indicator"):
                vals[rng.random(n) < 0.1] = pd.NA
            out[c] = vals
        else:
            vals = pd.array(rng.random(n) * 60, dtype="Float64")
            if f.missing in ("null", "indicator"):
                vals[rng.random(n) < 0.1] = pd.NA
            out[c] = vals
    return pd.DataFrame(out)


def synthetic_data(n: int, set_name: str = "full", seed: int = 0) -> ModelData:
    """Features plus a label that depends on a few columns, and meta with registration years."""
    X = synthetic_features(n, set_name, seed)
    rng = np.random.default_rng(seed + 100)
    signal = (X["phase"] == "PHASE3").astype(float) + 0.03 * X["sponsor_prior_registered"].astype(float)
    y = (rng.random(n) < 1 / (1 + np.exp(-(signal - 1.5)))).astype(int)
    meta = pd.DataFrame({"nct_id": [f"NCT{i:08d}" for i in range(n)], "role": "train",
                         "registration_year": rng.integers(2008, 2015, n), "phase": X["phase"].astype(object),
                         "overall_status": np.where(y == 1, "TERMINATED", "COMPLETED")})
    return ModelData(X=X, y=pd.Series(y, name="y"), meta=meta, role="train", view="latest", set_name=set_name,
                     feature_version=D.version)


def write_cohort_table(path) -> None:
    """A tiny cohort table with every role, including held-out rows with labels."""
    rows = []
    for role, year in (("train", 2010), ("validation", 2015), ("heldout", 2017), ("drift_dev", 2019)):
        for i, (status, label, sens) in enumerate((("COMPLETED", 0, 0), ("TERMINATED", 1, 1), ("UNKNOWN", None, 1))):
            rows.append({"nct_id": f"NCT{year}{i:04d}", "role": role, "registration_year": year, "phase": "PHASE2",
                         "overall_status": status, "label": label, "label_unknown_as_terminated": sens,
                         "rq1_eligible": role in ("train", "validation", "heldout") and label is not None})
    df = pd.DataFrame(rows)
    df["label"] = df["label"].astype("Int8")
    df["label_unknown_as_terminated"] = df["label_unknown_as_terminated"].astype("Int8")
    df.to_parquet(path, index=False)


# ------------------------------------------------------------------------- held-out guard


def test_guard_refuses_heldout_without_reading(tmp_path):
    missing = tmp_path / "does_not_exist.parquet"
    # The guard fires before any file is opened: a missing file would raise something else.
    with pytest.raises(HeldOutGuardError):
        load_labels(["heldout"], path=missing)
    with pytest.raises(HeldOutGuardError):
        load_labels(["train", "heldout"], path=missing)
    with pytest.raises(HeldOutGuardError):
        check_roles(("validation", "heldout"))


def test_development_roles_never_return_heldout_rows(tmp_path):
    path = tmp_path / "cohort.parquet"
    write_cohort_table(path)
    out = load_labels(["train", "validation", "drift_dev"], path=path)
    assert "heldout" not in set(out["role"])
    assert set(out["overall_status"]) == {"COMPLETED", "TERMINATED"}
    sens = load_labels(["train"], label="sensitivity", path=path)
    assert sorted(sens["y"]) == [0, 1, 1]  # unknown counted as terminated


def test_confirmatory_flag_is_the_only_way_in(tmp_path):
    path = tmp_path / "cohort.parquet"
    write_cohort_table(path)
    out = load_labels(["heldout"], path=path, confirmatory=True)
    assert set(out["role"]) == {"heldout"} and len(out) == 2


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        check_roles(["test"])


# --------------------------------------------------------------------------- preprocessing


def test_duration_rule_sets_negative_to_null():
    X = pd.DataFrame({"planned_duration_days": pd.array([-5, 0, 300, None], dtype="Int64")})
    out, n = apply_duration_rule(X)
    assert n == 1
    assert out["planned_duration_days"].isna().tolist() == [True, False, False, True]
    assert X["planned_duration_days"].iloc[0] == -5  # input untouched


def test_kinds_follow_dictionary_types():
    kinds = column_kinds(D.feature_columns("full"), D)
    assert "phase" in kinds["category"] and "enrollment" in kinds["count"]
    assert "sponsor_prior_termination_rate" in kinds["continuous"] and "min_age_none" in kinds["binary"]
    assert sum(len(v) for v in kinds.values()) == len(D.feature_columns("full"))


def test_linear_preprocessor_fitted_on_train_only():
    train = synthetic_features(400, seed=1)
    val = synthetic_features(300, seed=2)
    val["enrollment"] = val["enrollment"] * 50  # validation on a different scale
    pre = LinearPreprocessor(list(train.columns), D).fit(train)
    count_pipe = pre.transformer.named_transformers_["count"]
    enroll_i = pre.kinds["count"].index("enrollment")
    logged = np.log1p(train["enrollment"].astype(float).dropna())
    assert count_pipe.named_steps["impute"].statistics_[enroll_i] == pytest.approx(np.median(logged))
    before = count_pipe.named_steps["scale"].mean_.copy()
    out_val = pre.transform(val)
    after = count_pipe.named_steps["scale"].mean_
    np.testing.assert_array_equal(before, after)  # transform never refits
    # Train-fitted scaling: train columns centre near 0, the rescaled validation column doesn't.
    names = pre.feature_names()
    j = names.index("count__enrollment")
    assert abs(pre.transform(train)[:, j].mean()) < 1e-8
    assert out_val[:, j].mean() > 1.0


def test_validation_only_category_encodes_as_zeros():
    train = synthetic_features(200, seed=3)
    train["masking"] = pd.array(["DOUBLE"] * 100 + ["NONE"] * 100, dtype="string")
    val = synthetic_features(5, seed=4)
    val["masking"] = pd.array(["TRIPLE"] * 5, dtype="string")  # never seen in train
    pre = LinearPreprocessor(list(train.columns), D).fit(train)
    out = pre.transform(val)
    masking_cols = [i for i, n in enumerate(pre.feature_names()) if n.startswith("category__masking_")]
    assert len(masking_cols) == 2
    assert (out[:, masking_cols] == 0).all()


def test_archive_view_reuses_train_transform():
    train = synthetic_features(300, seed=5)
    latest = synthetic_features(50, seed=6)
    archive = latest.copy()
    archive.loc[:9, "enrollment"] = archive.loc[:9, "enrollment"] + 100  # values edited after registration
    pre = LinearPreprocessor(list(train.columns), D).fit(train)
    a, b = pre.transform(latest), pre.transform(archive)
    np.testing.assert_array_equal(a[10:], b[10:])  # unchanged trials encode identically in both views
    # Row-wise: a trial's encoding doesn't depend on which other trials are transformed with it.
    np.testing.assert_array_equal(pre.transform(archive.iloc[[3]]), b[[3]])


def test_tree_frame_uses_dictionary_levels():
    X = synthetic_features(10, seed=7)
    X.loc[0, "phase"] = "NOT_A_PHASE"
    X.loc[1, "planned_duration_days"] = -3
    out = tree_frame(X, D)
    assert list(out["phase"].cat.categories) == list(D.feature("phase").values)
    assert pd.isna(out.loc[0, "phase"])
    assert np.isnan(out.loc[1, "planned_duration_days"])
    assert out["enrollment"].dtype == float


# --------------------------------------------------------------------------------- metrics


@pytest.fixture
def scored():
    rng = np.random.default_rng(11)
    y = (rng.random(2000) < 0.15).astype(int)
    p = np.clip(0.15 + 0.2 * (y - 0.15) + rng.normal(0, 0.1, 2000), 0.001, 0.999)
    p = np.round(p, 2)  # force many ties
    return y, p


def test_metrics_match_scikit_learn(scored):
    y, p = scored
    assert M.auroc(y, p) == pytest.approx(skm.roc_auc_score(y, p), abs=1e-12)
    assert M.auprc(y, p) == pytest.approx(skm.average_precision_score(y, p), abs=1e-12)
    assert M.brier(y, p) == pytest.approx(skm.brier_score_loss(y, p), abs=1e-12)
    assert M.log_loss(y, p) == pytest.approx(skm.log_loss(y, p), abs=1e-12)


def test_metrics_known_answers():
    y = np.array([0, 0, 1, 1])
    assert M.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.auroc(y, [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert M.auroc(y, [0.5] * 4) == 0.5
    assert M.auprc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.auprc(y, [0.5] * 4) == 0.5  # constant score: prevalence
    # Ranking [pos, neg, pos, neg]: precision 1 at recall .5, 2/3 at recall 1.
    assert M.auprc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)
    assert M.brier([0, 1], [0.0, 1.0]) == 0.0
    assert M.brier([0, 1], [1.0, 0.0]) == 1.0


def test_capture_at_k():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.arange(10, 0, -1) / 10  # strictly decreasing: top 10% is row 0, top 20% rows 0-1
    assert M.capture_at(y, p, 0.10) == pytest.approx(1 / 3)
    assert M.capture_at(y, p, 0.20) == pytest.approx(1 / 3)
    assert M.capture_at(y, p, 0.30) == pytest.approx(2 / 3)
    assert M.capture_at(y, p, 1.0) == pytest.approx(1.0)
    # Constant scores: ties shared in proportion, so capture equals the fraction taken.
    assert M.capture_at(y, np.full(10, 0.3), 0.2) == pytest.approx(0.2)
    # A tie straddling the cut: 2 of 3 tied rows fit, 1 of them positive -> 2/3 of a hit.
    y2, p2 = np.array([1, 1, 0, 0, 0, 0]), np.array([0.9, 0.5, 0.5, 0.5, 0.1, 0.1])
    assert M.capture_at(y2, p2, 0.5) == pytest.approx((1 + 2 / 3) / 2)


def test_capture_against_brute_force_tie_breaking():
    rng = np.random.default_rng(3)
    y = (rng.random(60) < 0.3).astype(int)
    p = rng.integers(0, 6, 60) / 5
    k = int(0.2 * 60)
    draws = []
    for _ in range(4000):  # random tie-breaking, averaged
        order = np.lexsort((rng.random(60), -p))
        draws.append(y[order[:k]].sum() / y.sum())
    assert M.capture_at(y, p, 0.2) == pytest.approx(np.mean(draws), abs=0.01)


def test_bootstrap_is_reproducible_and_covers_point(scored):
    y, p = scored
    a, b = M.bootstrap_ci(y, p, n_boot=200), M.bootstrap_ci(y, p, n_boot=200)
    assert a == b
    for name, (low, high) in a.items():
        point = {"auroc": M.auroc, "auprc": M.auprc, "brier": M.brier, "log_loss": M.log_loss}.get(name)
        if point:
            assert low <= point(y, p) <= high


def test_paired_gap_of_identical_scores_is_zero(scored):
    y, p = scored
    gaps = M.paired_bootstrap_gap(y, p, p, n_boot=100)
    for g in gaps.values():
        assert g["gap"] == 0 and g["low"] == 0 and g["high"] == 0


def test_paired_gap_sign(scored):
    y, p = scored
    noisy = np.clip(p + np.random.default_rng(1).normal(0, 0.2, len(p)), 0.001, 0.999)
    g = M.paired_bootstrap_gap(y, p, noisy, n_boot=200)["auroc"]
    assert g["gap"] > 0 and g["low"] > 0


def test_reliability_bins(scored):
    y, p = scored
    rel = M.reliability(y, p, n_bins=10)
    assert rel["n"].sum() == len(y) and len(rel) == 10
    assert rel["mean_score"].is_monotonic_increasing


def test_by_group():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.9, 0.2, 0.8, 0.9, 0.1])
    out = M.by_group(y, p, ["A", "A", "A", "A", "B", "B"]).set_index("group")
    assert out.loc["A", "auroc"] == 1.0 and out.loc["B", "auroc"] == 0.0


# ------------------------------------------------------------------------ selection, runs


def test_tie_margin_is_absolute_not_rounding():
    # The case from the first model step: 0.2437 and 0.2434 round to different 3-decimal
    # values (0.244, 0.243) but are 0.0003 apart, so they tie and the lower Brier wins.
    table = pd.DataFrame({"auprc": [0.2437, 0.2434], "brier": [0.1130, 0.1123]})
    assert tr.best_candidate(table) == 1
    # Same AUPRC order, Brier order reversed: the higher AUPRC also has the lower Brier.
    table = pd.DataFrame({"auprc": [0.2437, 0.2434], "brier": [0.1123, 0.1130]})
    assert tr.best_candidate(table) == 0


def test_tie_margin_boundaries():
    assert tr.TIE_MARGIN == 0.001
    # Exactly 0.001 apart (in decimal) is within the margin, despite float rounding.
    table = pd.DataFrame({"auprc": [0.3012, 0.3002], "brier": [0.105, 0.100]})
    assert tr.best_candidate(table) == 1
    # 0.0011 apart is not tied: the higher AUPRC wins whatever its Brier.
    table = pd.DataFrame({"auprc": [0.3013, 0.3002], "brier": [0.105, 0.100]})
    assert tr.best_candidate(table) == 0
    # Ties are measured from the best, not chained: 0.2995 ties with 0.3000, 0.2985 does
    # not, so its lower Brier can't win.
    table = pd.DataFrame({"auprc": [0.3000, 0.2995, 0.2985], "brier": [0.110, 0.105, 0.090]})
    assert tr.best_candidate(table) == 1
    assert tr.tied_with_best(table["auprc"]).tolist() == [True, True, False]
    # Rounding would have split 0.30049 and 0.30051 (0.300 vs 0.301); the margin ties them.
    table = pd.DataFrame({"auprc": [0.30051, 0.30049], "brier": [0.11, 0.10]})
    assert tr.best_candidate(table) == 1


def test_tree_candidates_fixed_distinct_and_aligned():
    for family in tr.TREE_FAMILIES:
        a, b = tr.tree_candidates(family), tr.tree_candidates(family)
        assert a == b and len(a) == tr.N_TREE_CANDIDATES
        assert len({tuple(sorted(c.items())) for c in a}) == len(a)
    # Same-shaped spaces and one draw seed: candidate i sits at the same grid position in each.
    assert [len(v) for v in tr.XGB_SPACE.values()] == [len(v) for v in tr.LGBM_SPACE.values()]
    for cx, cl in zip(tr.tree_candidates("xgb"), tr.tree_candidates("lgbm")):
        pos_x = [tr.XGB_SPACE[k].index(v) for k, v in cx.items()]
        pos_l = [tr.LGBM_SPACE[k].index(v) for k, v in cl.items()]
        assert pos_x == pos_l
        assert cx["learning_rate"] == cl["learning_rate"] and cx["subsample"] == cl["subsample"]


def test_small_run_is_reproducible():
    train, val = synthetic_data(600, "honest", seed=21), synthetic_data(200, "honest", seed=22)
    config = {"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 20, "colsample_bytree": 0.8,
              "subsample": 0.85, "reg_lambda": 1.0}
    m1, m2 = tr.fit_lgbm(train, D, config, seed=3), tr.fit_lgbm(train, D, config, seed=3)
    np.testing.assert_array_equal(m1.predict(val.X, D), m2.predict(val.X, D))
    r1 = tr.run_family("logreg", train, val, D, "test")
    r2 = tr.run_family("logreg", train, val, D, "test")
    pd.testing.assert_frame_equal(r1.candidates, r2.candidates)
    assert 0 <= r1.best["auprc"] <= 1


def test_inner_split_uses_last_train_year():
    train = synthetic_data(300, "honest", seed=5)
    fit_rows, stop_rows = tr.inner_split(train)
    years = train.meta["registration_year"]
    assert set(years[stop_rows]) == {years.max()} and years.max() not in set(years[fit_rows])


def test_base_rate_scores_train_prevalence():
    train, val = synthetic_data(300, "honest", seed=8), synthetic_data(50, "honest", seed=9)
    m = tr.fit_base_rate(train)
    assert (m.predict(val.X, D) == train.y.mean()).all()


# ---------------------------------------------------------------------------------- preview


def _preview_data(ids, y, view):
    X = synthetic_features(len(ids), "honest", seed=1)
    meta = pd.DataFrame({"nct_id": ids, "role": "drift_dev", "registration_year": 2019, "phase": "PHASE2",
                         "overall_status": "COMPLETED"})
    return ModelData(X, pd.Series(y, name="y"), meta, "drift_dev", view, "honest", D.version)


def test_preview_pairing_requires_same_trials():
    ids, y = ["NCT1", "NCT2", "NCT3"], [0, 1, 0]
    good = {"a": _preview_data(ids, y, "latest"), "b": _preview_data(ids, y, "archive")}
    got_ids, got_y = check_paired(good)
    assert list(got_ids) == ids and list(got_y) == y
    with pytest.raises(ValueError):
        check_paired({"a": good["a"], "b": _preview_data(["NCT1", "NCT2", "NCT4"], y, "archive")})
    with pytest.raises(ValueError):
        check_paired({"a": good["a"], "b": _preview_data(ids, [1, 1, 0], "archive")})


def test_assemble_aligns_both_views_on_nct_id():
    labels = pd.DataFrame({"nct_id": ["NCT2", "NCT1"], "role": "drift_dev", "registration_year": 2019,
                           "phase": "PHASE2", "overall_status": "COMPLETED", "y": [1, 0]})
    feats = synthetic_features(3, "honest", seed=2)
    feats.insert(0, "nct_id", ["NCT3", "NCT1", "NCT2"])
    cols = D.feature_columns("honest")
    a = assemble(labels, feats, cols, "drift_dev", "latest", "honest", D.version)
    b = assemble(labels, feats.iloc[::-1], cols, "drift_dev", "archive", "honest", D.version)
    assert list(a.meta["nct_id"]) == ["NCT1", "NCT2"] and list(a.y) == [0, 1]
    check_paired({"latest": a, "archive": b})


def test_preview_refuses_without_selection():
    with pytest.raises(SelectionNotFixed):
        check_selection({"status": "proposed"})
    with pytest.raises(SelectionNotFixed):
        check_selection({"status": "selected (exploratory)", "selected_at_utc": "2026-12-01T00:00:00+00:00",
                         "selected": {"full": {}}})


def test_saved_run_reloads_and_scores_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "models_dir", lambda: tmp_path)
    train, val = synthetic_data(300, "honest", seed=31), synthetic_data(80, "honest", seed=32)
    run = tr.run_family("logreg", train, val, D, "test")
    tr.save_run(run, train, D)
    loaded = tr.load_model(run.run_id)
    np.testing.assert_array_equal(loaded.predict(val.X, D), run.model.predict(val.X, D))
    assert (tmp_path / run.run_id / "run.json").exists()


def test_save_run_refuses_a_main_module_class(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "models_dir", lambda: tmp_path)
    train, val = synthetic_data(100, "honest", seed=33), synthetic_data(30, "honest", seed=34)
    run = tr.run_family("base_rate", train, val, D, "test")
    Stray = type("FittedModel", (tr.FittedModel,), {"__module__": "__main__"})
    run.model = Stray(**{f: getattr(run.model, f) for f in run.model.__dataclass_fields__})
    with pytest.raises(RuntimeError):
        tr.save_run(run, train, D)


# --------------------------------------------------------------------------------- XGBoost

XGB_CONFIG = {"max_depth": 3, "learning_rate": 0.1, "min_child_weight": 2, "colsample_bytree": 0.8,
              "subsample": 0.85, "reg_lambda": 1.0}


def test_xgb_validation_only_category():
    # Train never sees masking TRIPLE; it is a dictionary level, so the frame codes it the
    # same way in every band and the fitted model scores it (as an unseen branch) without error.
    train = synthetic_data(500, "honest", seed=41)
    train.X["masking"] = pd.array(["DOUBLE", "NONE"] * 250, dtype="string")
    val = synthetic_features(20, "honest", seed=42)
    val["masking"] = pd.array(["TRIPLE"] * 10 + ["NOT_A_LEVEL"] * 10, dtype="string")
    frame = tree_frame(val, D)
    assert list(frame["masking"].cat.categories) == list(D.feature("masking").values)
    assert (frame["masking"].iloc[:10] == "TRIPLE").all() and frame["masking"].iloc[10:].isna().all()
    m = tr.fit_xgb(train, D, XGB_CONFIG, seed=0)
    p = m.predict(val, D)
    assert p.shape == (20,) and np.isfinite(p).all()


def test_xgb_frame_learns_nothing_and_scores_row_wise():
    # Train-only fit: the frame builder has no state, and a trained model's score for a
    # trial doesn't depend on which other trials are scored with it.
    train = synthetic_data(500, "honest", seed=43)
    val = synthetic_features(60, "honest", seed=44)
    pd.testing.assert_frame_equal(tree_frame(val.iloc[[5]], D), tree_frame(val, D).iloc[[5]])
    m = tr.fit_xgb(train, D, XGB_CONFIG, seed=0)
    np.testing.assert_allclose(m.predict(val.iloc[[5, 6]], D), m.predict(val, D)[[5, 6]], rtol=0, atol=1e-7)
    # Validation on a different scale changes no part of the fitted model.
    dumped = m.estimator.get_booster().save_raw("json")
    scaled = val.copy()
    scaled["sponsor_prior_registered"] = scaled["sponsor_prior_registered"] * 50
    m.predict(scaled, D)
    assert m.estimator.get_booster().save_raw("json") == dumped


def test_xgb_archive_view_through_the_same_frame():
    train = synthetic_data(500, "full", seed=45)
    latest = synthetic_features(50, "full", seed=46)
    archive = latest.copy()
    archive.loc[:9, "enrollment"] = archive.loc[:9, "enrollment"] + 500  # edited after registration
    m = tr.fit_xgb(train, D, XGB_CONFIG, seed=0)
    a, b = m.predict(latest, D), m.predict(archive, D)
    np.testing.assert_array_equal(a[10:], b[10:])  # unchanged trials score identically in both views
    pd.testing.assert_frame_equal(tree_frame(latest, D).iloc[10:], tree_frame(archive, D).iloc[10:])


class _Recorder:
    """Wraps a classifier class to record the rows each fit sees and its eval set."""

    calls: list = []

    @classmethod
    def wrap(cls, base):
        calls = cls.calls

        class Wrapped(base):
            def fit(self, X, y, **kw):
                ev = kw.get("eval_set") or ([(kw["eval_X"][0], kw["eval_y"][0])] if "eval_X" in kw else None)
                calls.append({"fit_index": list(X.index), "eval_index": list(ev[0][0].index) if ev else None})
                return super().fit(X, y, **kw)

        return Wrapped


@pytest.mark.parametrize("family", ["xgb", "lgbm"])
def test_early_stopping_stays_inside_train(monkeypatch, family):
    train = synthetic_data(600, "honest", seed=47)
    _Recorder.calls = []
    if family == "xgb":
        monkeypatch.setattr(tr.xgb, "XGBClassifier", _Recorder.wrap(tr.xgb.XGBClassifier))
        fit, config = tr.fit_xgb, XGB_CONFIG
    else:
        monkeypatch.setattr(tr.lgb, "LGBMClassifier", _Recorder.wrap(tr.lgb.LGBMClassifier))
        fit = tr.fit_lgbm
        config = {"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 20, "colsample_bytree": 0.8,
                  "subsample": 0.85, "reg_lambda": 1.0}
    m = fit(train, D, config, seed=0)
    probe, final = _Recorder.calls
    years = train.meta["registration_year"]
    last = set(np.flatnonzero(years == years.max()))
    assert set(probe["eval_index"]) == last  # stopping set: the last train year only
    assert set(probe["fit_index"]) == set(range(len(train))) - last
    assert final["eval_index"] is None and final["fit_index"] == list(range(len(train)))  # refit on all train
    assert 1 <= m.params["n_estimators"] <= tr.TREE_MAX_ROUNDS


def test_xgb_fixed_seed_reproducible():
    train, val = synthetic_data(600, "honest", seed=48), synthetic_data(200, "honest", seed=49)
    m1, m2 = tr.fit_xgb(train, D, XGB_CONFIG, seed=3), tr.fit_xgb(train, D, XGB_CONFIG, seed=3)
    np.testing.assert_array_equal(m1.predict(val.X, D), m2.predict(val.X, D))
    assert m1.params == m2.params
    # Subsampling is on, so another seed gives another model.
    m3 = tr.fit_xgb(train, D, XGB_CONFIG, seed=4, rounds=m1.params["n_estimators"])
    assert not np.array_equal(m1.predict(val.X, D), m3.predict(val.X, D))
    r1 = tr.run_family("xgb", train, val, D, "test", configs=[XGB_CONFIG])
    r2 = tr.run_family("xgb", train, val, D, "test", configs=[XGB_CONFIG])
    pd.testing.assert_frame_equal(r1.candidates, r2.candidates)


def test_fixed_rounds_skip_early_stopping():
    train, val = synthetic_data(400, "honest", seed=50), synthetic_data(100, "honest", seed=51)
    run = tr.run_family("xgb", train, val, D, "test", configs=[XGB_CONFIG], rounds=17)
    assert run.model.params["n_estimators"] == 17 and run.model.estimator.get_booster().num_boosted_rounds() == 17


def test_saved_xgb_run_reloads_and_scores_the_same(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "models_dir", lambda: tmp_path)
    train, val = synthetic_data(400, "honest", seed=52), synthetic_data(80, "honest", seed=53)
    run = tr.run_family("xgb", train, val, D, "test", configs=[XGB_CONFIG])
    tr.save_run(run, train, D)
    loaded = tr.load_model(run.run_id)
    np.testing.assert_array_equal(loaded.predict(val.X, D), run.model.predict(val.X, D))


def test_xgb_gain_importances():
    from trial_termination_risk.models.select import gain_importances

    train = synthetic_data(500, "honest", seed=54)
    imp = gain_importances(tr.fit_xgb(train, D, XGB_CONFIG, seed=0))
    assert set(imp["column"]) == set(D.feature_columns("honest"))
    assert imp["gain_share"].sum() == pytest.approx(1.0) and (imp["gain_share"] >= 0).all()


# --------------------------------------------------------------------------- library check


BASE = {"diff": -0.02, "ci_low": -0.035, "ci_high": -0.005, "seed_mean_diff": -0.015}


def _cond(**over):
    a = {**BASE, **over}
    return an.library_check_conditions(a["diff"], a["ci_low"], a["ci_high"], a["seed_mean_diff"])


def test_library_check_triggers_when_all_hold():
    c = _cond()
    assert all(c.values()) and an.library_check_triggered(c)


@pytest.mark.parametrize("over, failing", [
    ({"diff": 0.004, "ci_low": 0.001, "ci_high": 0.008, "seed_mean_diff": -0.015}, "xgb_worse"),
    ({"ci_low": -0.035, "ci_high": 0.002}, "ci_excludes_zero"),
    ({"seed_mean_diff": 0.012}, "seed_means_agree"),
    ({"seed_mean_diff": -0.0099}, "seed_gap_at_least_min"),
])
def test_library_check_each_condition_in_turn(over, failing):
    c = _cond(**over)
    assert not c[failing]
    assert not an.library_check_triggered(c)
    assert all(v for k, v in c.items() if k != failing) or failing == "xgb_worse"


def test_library_check_seed_gap_boundary_and_zero():
    assert _cond(seed_mean_diff=-0.01)["seed_gap_at_least_min"]  # exactly 0.01 counts
    assert not _cond(seed_mean_diff=0.0)["seed_means_agree"]  # no direction to agree with


def test_library_check_end_to_end_on_synthetic_scores():
    rng = np.random.default_rng(5)
    y = (rng.random(3000) < 0.15).astype(int)
    good = np.clip(0.15 + 0.3 * (y - 0.15) + rng.normal(0, 0.08, 3000), 0.001, 0.999)
    poor = np.clip(good + rng.normal(0, 0.15, 3000), 0.001, 0.999)
    worse = an.library_check(y, poor, good, [0.30] * 5, [0.33] * 5)  # XGBoost clearly worse
    assert worse["diff_xgb_minus_lgbm"] < 0 and worse["triggered"]
    same = an.library_check(y, good, good, [0.33] * 5, [0.33] * 5)
    assert same["diff_xgb_minus_lgbm"] == 0 and not same["triggered"]
    small = an.library_check(y, poor, good, [0.325] * 5, [0.33] * 5)  # seed-mean gap under 0.01
    assert not small["triggered"]


# -------------------------------------------------------------------------- decomposition


def test_decomposition_groups_from_the_dictionary():
    groups = an.decomposition_groups(D)
    full, honest = set(D.feature_columns("full")), set(D.feature_columns("honest"))
    # Enrollment first and on its own: exactly the columns of enrollment and its type.
    assert groups[0].key == "enrollment"
    assert set(groups[0].columns) == set(D.feature("enrollment").columns) | set(D.feature("enrollment_type").columns)
    removed = [c for g in groups for c in g.columns]
    assert len(removed) == len(set(removed))  # disjoint
    assert set(removed) == full - honest  # together: everything full has beyond honest
    by_col = D.column_feature()
    for g in groups:
        assert g.columns and {by_col[c].group for c in g.columns} == {g.dictionary_group}
        assert not set(g.columns) & honest
    keys = [g.key for g in groups]
    assert len(keys) == len(set(keys)) and "scale_rest" in keys and "oversight" not in keys


def test_decomposition_groups_follow_dictionary_changes():
    # Move number_of_arms into honest: the design group has nothing left to remove, and no
    # code change is needed for the groups to follow.
    arms = D.feature("number_of_arms")
    moved = dataclasses.replace(arms, sets=tuple(D.set_names))
    d2 = dataclasses.replace(D, features=tuple(moved if f.name == "number_of_arms" else f for f in D.features))
    keys = [g.key for g in an.decomposition_groups(d2)]
    assert "design" not in keys and "design" in [g.key for g in an.decomposition_groups(D)]


def test_decomposition_flags_mixed_and_variant_groups():
    groups = {g.key: g for g in an.decomposition_groups(D)}
    assert groups["design"].kept_in_full > 0  # phase, masking ... stay
    assert groups["therapeutic_area"].in_other_sets == ("honest_plus_ta",)
    assert "honest_plus_collaborators" in groups["sponsors"].in_other_sets
    assert groups["enrollment"].in_other_sets == ()


def test_reduced_model_drops_only_the_group():
    data = synthetic_data(50, "full", seed=55)
    g = an.decomposition_groups(D)[0]
    r = an.reduced(data, g)
    assert list(r.X.columns) == [c for c in data.X.columns if c not in g.columns]
    assert r.y.equals(data.y) and r.meta.equals(data.meta)


# ---------------------------------------------------------------- paired comparisons, preview


def test_paired_contrast_matches_gap_and_cancels(scored):
    y, p = scored
    noisy = np.clip(p + np.random.default_rng(2).normal(0, 0.1, len(p)), 0.001, 0.999)
    gap = M.paired_bootstrap_gap(y, p, noisy, n_boot=100)
    con = M.paired_bootstrap_contrast(y, [p, noisy], [1, -1], n_boot=100)
    for m in gap:
        assert con[m]["gap"] == pytest.approx(gap[m]["gap"])
        assert con[m]["low"] == pytest.approx(gap[m]["low"]) and con[m]["high"] == pytest.approx(gap[m]["high"])
    # The same gap under two "libraries" differs by exactly zero in every draw.
    same = M.paired_bootstrap_contrast(y, [p, noisy, p, noisy], [1, -1, -1, 1], n_boot=50)
    assert all(v["gap"] == 0 and v["low"] == 0 and v["high"] == 0 for v in same.values())


def test_honest_comparison_requires_same_trials():
    a = pd.DataFrame({"nct_id": ["NCT1", "NCT2", "NCT3", "NCT4"], "y": [0, 1, 0, 1], "p": [0.1, 0.9, 0.2, 0.8]})
    b = a.assign(p=[0.5, 0.5, 0.5, 0.5])
    out = an.paired_comparison(a, b)
    assert set(out) == {"auprc", "auroc", "brier"} and out["auroc"]["gap"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        an.paired_comparison(a, b.assign(nct_id=["NCT1", "NCT2", "NCT3", "NCT5"]))
    with pytest.raises(ValueError):
        an.paired_comparison(a, b.assign(y=[1, 1, 0, 1]))


def _selected_config():
    return {"status": "selected (exploratory)", "selected_at_utc": "2026-12-05T00:00:00+00:00",
            "selected": {s: {"family": "xgb", "run_id": f"b_{s}_xgb"} for s in ("full", "honest")},
            "reference": {s: {"lgbm": {"run_id": f"b_{s}_lgbm"}} for s in ("full", "honest")}}


def test_preview_selection_and_run_ids_for_both_libraries():
    cfg = _selected_config()
    check_selection(cfg)
    assert LIBRARIES[0] == tr.PRIMARY_FAMILY == "xgb"
    assert run_ids(cfg, "xgb") == {"full": "b_full_xgb", "honest": "b_honest_xgb"}
    assert run_ids(cfg, "lgbm") == {"full": "b_full_lgbm", "honest": "b_honest_lgbm"}
    no_ref = _selected_config()
    del no_ref["reference"]["honest"]["lgbm"]
    with pytest.raises(SelectionNotFixed):
        check_selection(no_ref)
    old_rule = _selected_config()
    old_rule["selected"]["honest"]["family"] = "lgbm"  # a v1-style family pick
    with pytest.raises(SelectionNotFixed):
        check_selection(old_rule)


def test_preview_pairing_for_both_libraries(scored):
    # Both libraries' conditions are scored on one trial table; the gap difference uses one
    # resample for all four score columns, so equal library scores give exactly zero.
    y, p = scored
    archive = np.clip(p - 0.05, 0.001, 0.999)
    scores = pd.DataFrame({"y": y, "xgb__published_style": p, "xgb__near_registration": archive,
                           "lgbm__published_style": p, "lgbm__near_registration": archive})
    diff = leakage_gap_difference(y, scores, "xgb__published_style", "xgb__near_registration",
                                  "lgbm__published_style", "lgbm__near_registration")
    assert all(v["gap"] == 0 and v["low"] == 0 and v["high"] == 0 for v in diff.values())


# ------------------------------------------------------------------------------- rename


def test_condition_two_is_near_registration_everywhere():
    from trial_termination_risk.models.preview import CONDITIONS

    assert [c.key for c in CONDITIONS] == ["published_style", "near_registration", "honest"]
    old = re.compile(r"at_registration|at[- ]registration:|at-registration condition|"
                     r"full model at registration", re.IGNORECASE)
    files = [*sorted((REPO_ROOT / "src").rglob("*.py")), DOCS_DIR / "model_dev_results.md",
             DOCS_DIR / "model_dev_preview.md", REPO_ROOT / "configs" / "models_v2.yaml"]
    hits = [f"{f.relative_to(REPO_ROOT)}:{i}" for f in files if f.exists()
            for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1) if old.search(line)]
    assert not hits, hits

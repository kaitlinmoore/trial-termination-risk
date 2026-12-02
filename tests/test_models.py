"""Tests for the RQ1 model step: held-out guard, preprocessing fit, metrics, preview pairing, reproducibility.

Everything here runs on synthetic data built from the committed feature dictionary, so
the tests pass on a fresh clone with DATA_DIR unset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from trial_termination_risk.features.dictionary import load_dictionary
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
    lgbm_frame,
)
from trial_termination_risk.models.preview import SelectionNotFixed, check_paired, check_selection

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


def test_lgbm_frame_uses_dictionary_levels():
    X = synthetic_features(10, seed=7)
    X.loc[0, "phase"] = "NOT_A_PHASE"
    X.loc[1, "planned_duration_days"] = -3
    out = lgbm_frame(X, D)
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


def test_selection_rule_auprc_then_brier():
    table = pd.DataFrame({"auprc": [0.3012, 0.3014, 0.2900], "brier": [0.100, 0.105, 0.090]})
    assert tr.best_candidate(table) == 0  # AUPRC tie at 3 decimals, lower Brier wins
    table = pd.DataFrame({"auprc": [0.3012, 0.3021], "brier": [0.100, 0.105]})
    assert tr.best_candidate(table) == 1


def test_lgbm_candidates_fixed_and_distinct():
    a, b = tr.lgbm_candidates(), tr.lgbm_candidates()
    assert a == b and len(a) == tr.LGBM_N_CANDIDATES
    assert len({tuple(sorted(c.items())) for c in a}) == len(a)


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


def test_seed_mean_flip_is_checked_both_ways():
    from trial_termination_risk.models.select import seed_mean_winner

    class FakeRun:
        def __init__(self, auprc, brier):
            self.best = pd.Series({"auprc": auprc, "brier": brier})

    seeds = pd.DataFrame({"auprc": [0.2437, 0.2436], "brier": [0.1123, 0.1123]})
    # logreg selected on seed 0, but the LightGBM seed mean ties on AUPRC and wins on Brier.
    s = {"family": "logreg", "runs": {"logreg": FakeRun(0.2437, 0.1130)}, "seeds": seeds}
    assert seed_mean_winner(s) == "lgbm"
    s = {"family": "lgbm", "runs": {"logreg": FakeRun(0.2432, 0.1130)},
         "seeds": pd.DataFrame({"auprc": [0.240, 0.240], "brier": [0.1127, 0.1127]})}
    assert seed_mean_winner(s) == "logreg"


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

"""Model selection on validation, seed variance, exploratory analyses and the generated validation report.

Called by `train.main` once every run is fitted. For each feature set:

1. **Selection** (library settled 2026-12-05). The selected model is always XGBoost: the
   config with the highest validation AUPRC, where every candidate within 0.001 of the
   best (absolute difference) counts as tied and the lowest Brier among the tied wins.
   LightGBM, logistic regression and the base rate are **reference results**: the same
   rule picks each family's best config, which is reported and saved but never selected
   and never used downstream. Every metric is reported, not only the selection metric.
2. **Seed variance.** The selected XGBoost config and the best LightGBM config of the set
   are each refit with seeds 0-4 (seed 0 reproduces the search run, which is checked),
   and the mean and SD of each validation metric reported. Selection stays with the
   seed-0 search.
3. **Uncertainty.** Bootstrap CIs (1,000 resamples of validation trials) for the best
   candidate of every family; results by phase and reliability-curve data
   (uncalibrated, ten equal-count bins) for the selected model.
4. **Exploratory analyses** (`analyses.py`): the library check on `full` and `honest`,
   the leakage-gap decomposition refits of the selected `full` config, and the paired
   `honest_plus_ta` against `honest` comparison.
5. **Associations.** Gain importances of the selected XGBoost `full` and `honest` models
   (total gain, the analogue of LightGBM's gain), with LightGBM's as reference, read
   from the fit on train. They describe what a fitted model splits on, not what causes
   termination.

Outputs: `configs/models_v2.yaml` (status `selected (exploratory)`, the selection time,
metrics, run ids, the reference results, the library check and the decomposition runs),
written **before** the development preview may run (`preview.py` refuses otherwise), and
`docs/model_dev_results.md`. `configs/models_v1.yaml` is left as written: it records the
first model step's selection under the earlier rule (best family, 3-decimal ties).
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import yaml

from trial_termination_risk.features.dictionary import Dictionary
from trial_termination_risk.models import analyses as an
from trial_termination_risk.models import metrics
from trial_termination_risk.models import train as tr
from trial_termination_risk.models.data import ModelData
from trial_termination_risk.paths import CONFIG_DIR, DOCS_DIR

MODELS_CONFIG = CONFIG_DIR / "models_v2.yaml"
RESULTS_DOC = DOCS_DIR / "model_dev_results.md"
SELECTED_STATUS = "selected (exploratory)"
IMPORTANCE_SETS = ("full", "honest")
TOP_IMPORTANCES = 20
SEEDED_FAMILIES = ("xgb", "lgbm")
LF = chr(10)  # generated files are written with LF line endings on every platform
# Latest-record fields written or rewritten when a trial closes; shown by outcome in train.
LEAKAGE_CANDIDATES = ("enrollment", "number_of_sites", "number_of_countries", "planned_duration_days")
NOT_ADDITIVE = (
    "Contributions are not additive: the drops from removing groups one at a time need not sum to the "
    "full model's gap or its distance from the honest model. Correlated features can stand in for a removed "
    "group (for example sites and countries for enrollment), so a small change after removing a group does "
    "not mean the group carries no leakage."
)


def seed_refits(train: ModelData, val: ModelData, d: Dictionary, run: tr.Run, batch: str) -> pd.DataFrame:
    """Refit the run's selected tree config over `train.SEEDS`; one row of validation metrics per seed."""
    config = {k: v for k, v in run.model.params.items() if k != "n_estimators"}
    rows = []
    for seed in tr.SEEDS:
        seeded = tr.run_family(run.family, train, val, d, batch, seed=seed, configs=[config], tag=f"_seed{seed}")
        tr.save_run(seeded, train, d, {"seed_refit_of": run.run_id})
        rows.append({"seed": seed, "run_id": seeded.run_id, **seeded.best[list(metrics.METRIC_NAMES)].to_dict(),
                     "n_estimators": seeded.model.params["n_estimators"]})
    return pd.DataFrame(rows)


def train_by_outcome(train: ModelData, columns: list[str]) -> pd.DataFrame:
    """Train-band medians of numeric columns by outcome (to read a large importance)."""
    frame = train.X[columns].astype("Float64").astype(float)
    frame["outcome"] = np.where(train.y.to_numpy() == 1, "terminated", "completed")
    out = frame.groupby("outcome")[columns].median().reset_index()
    out.insert(1, "trials", frame.groupby("outcome").size().to_numpy())
    return out


def gain_importances(model: tr.FittedModel) -> pd.DataFrame:
    """Share of total split gain per column, and split counts, for either tree library.

    XGBoost's `total_gain` is the sum of gain over a column's splits, the same quantity as
    LightGBM's `gain`; XGBoost's plain `gain` is an average per split and is not used.
    Columns the model never splits on get zero.
    """
    if model.family == "xgb":
        booster = model.estimator.get_booster()
        total, weight = booster.get_score(importance_type="total_gain"), booster.get_score(importance_type="weight")
        cols = list(model.columns)
        gain = np.array([total.get(c, 0.0) for c in cols])
        splits = np.array([int(weight.get(c, 0)) for c in cols])
    elif model.family == "lgbm":
        booster = model.estimator.booster_
        cols = booster.feature_name()
        gain = booster.feature_importance(importance_type="gain")
        splits = booster.feature_importance(importance_type="split")
    else:
        raise ValueError(f"no gain importances for {model.family}")
    out = pd.DataFrame({"column": cols, "gain_share": gain / gain.sum(), "splits": splits})
    return out.sort_values("gain_share", ascending=False, kind="mergesort").reset_index(drop=True)


def train_share_by_level(train: ModelData, column: str) -> pd.DataFrame:
    """Train-band termination share by level of one category column (to read an importance)."""
    frame = pd.DataFrame({"level": train.X[column].astype(object).fillna("<null>"), "y": train.y.to_numpy()})
    out = frame.groupby("level")["y"].agg(trials="size", terminated_share="mean").reset_index()
    return out.sort_values("trials", ascending=False)


def _fmt(v, f: str = ".3f") -> str:
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else format(float(v), f)
    return str(v)


def md_table(frame: pd.DataFrame, formats: dict[str, str] | None = None) -> str:
    formats = formats or {}
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v, formats.get(c, ".3f")) for c, v in zip(cols, row)) + " |")
    return "\n".join(lines)


def ci_text(point: float, ci: tuple[float, float]) -> str:
    return f"{point:.3f} ({ci[0]:.3f}-{ci[1]:.3f})"


def gap_text(g: dict, f: str = "+.4f") -> str:
    return f"{format(g['gap'], f)} ({format(g['low'], f)} to {format(g['high'], f)})"


# ------------------------------------------------------------------------------ analyses


def run_library_check(summary: dict) -> dict:
    out = {}
    for set_name in an.LIBRARY_CHECK_SETS:
        if set_name not in summary:
            continue
        s = summary[set_name]
        vx, vl = s["runs"]["xgb"].val_scores, s["runs"]["lgbm"].val_scores
        an.same_trials(vx, vl)
        out[set_name] = an.library_check(vx["y"].to_numpy(), vx["p"].to_numpy(), vl["p"].to_numpy(),
                                         s["seeds"]["xgb"]["auprc"].to_numpy(), s["seeds"]["lgbm"]["auprc"].to_numpy())
    return out


def run_decomposition(summary: dict, d: Dictionary, batch: str) -> dict | None:
    """Refit the selected XGBoost `full` config without each group; score on validation."""
    if an.DECOMPOSITION_BASE not in summary:
        return None
    s = summary[an.DECOMPOSITION_BASE]
    train, val, base = s["train"], s["val"], s["runs"]["xgb"]
    config = {k: v for k, v in base.model.params.items() if k != "n_estimators"}
    rounds = int(base.model.params["n_estimators"])
    rows = []
    for g in an.decomposition_groups(d):
        tr_g, va_g = an.reduced(train, g), an.reduced(val, g)
        run = tr.run_family("xgb", tr_g, va_g, d, batch, configs=[config], rounds=rounds, tag=f"_minus_{g.key}")
        tr.save_run(run, tr_g, d, {"decomposition_of": base.run_id, "removed_group": g.key,
                                   "removed_columns": list(g.columns),
                                   "fixed_hyperparameters": "selected full XGBoost config and rounds, no search"})
        an.same_trials(run.val_scores, base.val_scores)
        y = run.val_scores["y"].to_numpy()
        ci = metrics.bootstrap_ci(y, run.val_scores["p"].to_numpy())
        change = metrics.paired_bootstrap_gap(y, run.val_scores["p"].to_numpy(), base.val_scores["p"].to_numpy())
        rows.append({"group": g, "run": run, "ci": ci, "change_vs_full": change})
        print(f"  decomposition -{g.key}: AUPRC {run.best['auprc']:.4f} ({run.run_id})", flush=True)
    return {"base_run": base.run_id, "rounds": rounds, "config": config, "rows": rows}


def run_honest_comparison(summary: dict) -> dict | None:
    a, b = an.HONEST_COMPARISON
    if a not in summary or b not in summary:
        return None
    return an.paired_comparison(summary[a]["runs"]["xgb"].val_scores, summary[b]["runs"]["xgb"].val_scores)


def select_and_report(results: dict[str, tuple[ModelData, ModelData, dict[str, tr.Run]]], d: Dictionary,
                      batch: str) -> dict:
    """Select XGBoost per feature set, refit seeds, run the analyses, write models_v2.yaml and the results doc."""
    summary: dict = {}
    for set_name, (train, val, runs) in results.items():
        cis = {f: metrics.bootstrap_ci(r.val_scores["y"], r.val_scores["p"]) for f, r in runs.items()}
        seeds = {f: seed_refits(train, val, d, runs[f], batch) for f in SEEDED_FAMILIES}
        sel = runs[tr.PRIMARY_FAMILY]
        summary[set_name] = {
            "train": train, "val": val, "runs": runs, "family": tr.PRIMARY_FAMILY, "cis": cis, "seeds": seeds,
            "by_phase": metrics.by_group(sel.val_scores["y"], sel.val_scores["p"], val.meta["phase"]),
            "reliability": metrics.reliability(sel.val_scores["y"], sel.val_scores["p"]),
        }
        print(f"{set_name}: selected {tr.PRIMARY_FAMILY} ({sel.run_id})", flush=True)

    analyses = {"library_check": run_library_check(summary),
                "decomposition": run_decomposition(summary, d, batch),
                "honest_comparison": run_honest_comparison(summary)}
    selected_at = datetime.now(UTC).isoformat(timespec="seconds")
    write_config(summary, analyses, batch, selected_at, d)
    RESULTS_DOC.write_text(render(summary, analyses, batch, selected_at, d), encoding="utf-8", newline=LF)
    print(f"Wrote {MODELS_CONFIG} and {RESULTS_DOC}")
    return summary


# -------------------------------------------------------------------------------- config


def _plain(v):
    return v.item() if hasattr(v, "item") else v


def _metrics_record(best: pd.Series, ci: dict) -> dict:
    return {"validation": {m: round(float(best[m]), 4) for m in metrics.METRIC_NAMES},
            "validation_ci95": {m: [round(x, 4) for x in ci[m]] for m in metrics.METRIC_NAMES}}


def write_config(summary: dict, analyses: dict, batch: str, selected_at: str, d: Dictionary) -> None:
    selected, reference, seed_variance = {}, {}, {}
    for set_name, s in summary.items():
        run = s["runs"][tr.PRIMARY_FAMILY]
        selected[set_name] = {
            "family": tr.PRIMARY_FAMILY,
            "run_id": run.run_id,
            "params": {k: _plain(v) for k, v in run.model.params.items()},
            **_metrics_record(run.best, s["cis"][tr.PRIMARY_FAMILY]),
            "n_validation": int(run.best["n"]),
            "candidates_within_tie_margin": int(tr.tied_with_best(run.candidates["auprc"]).sum()),
        }
        reference[set_name] = {
            f: {"run_id": s["runs"][f].run_id,
                "params": {k: _plain(v) for k, v in s["runs"][f].model.params.items()},
                **_metrics_record(s["runs"][f].best, s["cis"][f])}
            for f in tr.REFERENCE_FAMILIES
        }
        seed_variance[set_name] = {}
        for f in SEEDED_FAMILIES:
            sd = s["seeds"][f]
            seed_variance[set_name][f] = {
                "of_run": s["runs"][f].run_id,
                "seeds": list(tr.SEEDS),
                "seed_runs": list(sd["run_id"]),
                "mean": {m: round(float(sd[m].mean()), 4) for m in metrics.METRIC_NAMES},
                "sd": {m: round(float(sd[m].std(ddof=1)), 4) for m in metrics.METRIC_NAMES},
            }
    lib = {}
    for set_name, c in analyses["library_check"].items():
        lib[set_name] = {
            "auprc_xgb_seed0": round(c["auprc_xgb_seed0"], 4), "auprc_lgbm_seed0": round(c["auprc_lgbm_seed0"], 4),
            "diff_xgb_minus_lgbm": round(c["diff_xgb_minus_lgbm"], 4),
            "diff_ci95": [round(x, 4) for x in c["diff_ci95"]],
            "seed_mean_xgb": round(c["seed_mean_xgb"], 4), "seed_mean_lgbm": round(c["seed_mean_lgbm"], 4),
            "seed_mean_diff_xgb_minus_lgbm": round(c["seed_mean_diff_xgb_minus_lgbm"], 4),
            "conditions": {k: bool(v) for k, v in c["conditions"].items()},
            "triggered": bool(c["triggered"]),
        }
    decomposition = None
    if analyses["decomposition"]:
        dec = analyses["decomposition"]
        decomposition = {
            "base_run": dec["base_run"],
            "fixed_params": {**{k: _plain(v) for k, v in dec["config"].items()}, "n_estimators": dec["rounds"]},
            "reference_set": an.DECOMPOSITION_REFERENCE,
            "runs": {r["group"].key: {
                "run_id": r["run"].run_id, "dictionary_group": r["group"].dictionary_group,
                "removed_columns": list(r["group"].columns),
                "validation": {m: round(float(r["run"].best[m]), 4) for m in metrics.METRIC_NAMES},
                "auprc_change_vs_full": round(r["change_vs_full"]["auprc"]["gap"], 4),
            } for r in dec["rows"]},
        }
    honest_cmp = None
    if analyses["honest_comparison"]:
        a, b = an.HONEST_COMPARISON
        honest_cmp = {"comparison": f"{a} minus {b}, selected XGBoost models, same validation trials",
                      **{m: {"diff": round(g["gap"], 4), "ci95": [round(g["low"], 4), round(g["high"], 4)]}
                         for m, g in analyses["honest_comparison"].items()}}
    config = {
        "version": "models_v2",
        "status": SELECTED_STATUS,
        "selected_at_utc": selected_at,
        "batch": batch,
        "git": tr.git_commit(),
        "data": tr.data_versions(d),
        "environment": tr.environment(),
        "library": {
            "primary": "xgboost",
            "settled": "2026-12-05",
            "why": "the library of the two closest published termination models (Elkin and Zhu 2021; "
                   "Kavalci and Hartshorn 2023), so the published-style condition follows them more closely",
            "reference_results": "lightgbm, logistic regression and the base rate: run, reported and saved, "
                                 "never selected, never used downstream",
        },
        "selection_rule": {
            "metric": "validation AUPRC (latest view, validation band 2015-2016), within XGBoost",
            "tie_margin": tr.TIE_MARGIN,
            "tie_definition": f"every candidate whose AUPRC is within {tr.TIE_MARGIN} of the best "
                              "(absolute difference, not rounding) is tied",
            "tie_break": "lowest Brier score among the tied",
            "reference_families": "the same rule picks each reference family's best config",
            "settled": "metric 2026-12-01; tie margin 2026-12-05",
        },
        "families": {f: tr.search_space(f) for f in (tr.PRIMARY_FAMILY, *tr.REFERENCE_FAMILIES)},
        "preprocessing": {
            "status": "approved 2026-12-05",
            "negative_planned_duration": "set to null, then handled as missing",
            "logreg": "one-hot categories seen in train (unseen levels encode as zeros); booleans as 0/1; "
                      "integer features log1p, then median imputation with missing indicators, then standard "
                      "scaling; float features median imputation with indicators, then scaling; fitted on train",
            "trees": "one frame builder for XGBoost and LightGBM: native nulls; category features as pandas "
                     "categoricals with the dictionary's levels; nothing learned from data",
        },
        "selected": selected,
        "reference": reference,
        "seed_variance": seed_variance,
        "library_check": {
            "rule": "written 2026-12-05, before any XGBoost result: triggered if XGBoost is worse, the paired "
                    "bootstrap 95% CI of the seed-0 AUPRC difference excludes zero, the 5-seed means agree in "
                    "direction, and the seed-mean gap is at least 0.01 AUPRC; a trigger switches nothing",
            "sets": lib,
        },
        "decomposition": decomposition,
        "honest_comparison": honest_cmp,
    }
    header = (
        "# RQ1 model selection, version 2. Generated by trial_termination_risk.models.train; do not edit\n"
        "# by hand. Exploratory: XGBoost selected per feature set on the validation band (latest view)\n"
        "# by AUPRC, ties within 0.001 broken by Brier. LightGBM, logistic regression and the base rate\n"
        "# are reference results. Read by models/preview.py, which refuses to run unless status is\n"
        f"# '{SELECTED_STATUS}' and this file is committed. models_v1.yaml records the earlier selection.\n"
    )
    MODELS_CONFIG.write_text(header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                             encoding="utf-8", newline=LF)


def load_models_config() -> dict:
    return yaml.safe_load(MODELS_CONFIG.read_text(encoding="utf-8"))


# -------------------------------------------------------------------------------- report


def _family_row(f: str, r: tr.Run, ci: dict) -> dict:
    b = r.best
    params = ", ".join(f"{k}={_fmt(v, '.4g')}" for k, v in r.model.params.items()) or "-"
    return {"family": tr.FAMILY_LABELS[f], "role": "selected" if f == tr.PRIMARY_FAMILY else "reference",
            "AUPRC": ci_text(b["auprc"], ci["auprc"]), "AUROC": ci_text(b["auroc"], ci["auroc"]),
            "Brier": ci_text(b["brier"], ci["brier"]), "log_loss": f"{b['log_loss']:.4f}",
            "capture_10": f"{b['capture_10']:.3f}", "capture_20": f"{b['capture_20']:.3f}",
            "params": params, "run": r.run_id}


def render(summary: dict, analyses: dict, batch: str, selected_at: str, d: Dictionary) -> str:
    lines = [
        "# RQ1 models on validation (generated)",
        "",
        "Generated by `trial_termination_risk.models.train`; do not edit by hand. **Exploratory.** "
        "Models are trained on the train band (registered 2008-2014) and scored on the validation band "
        "(2015-2016), both on the latest record, RQ1-eligible trials only (completed or terminated). "
        "No held-out trial is loaded or scored. Probabilities are uncalibrated (calibration is a later "
        f"step). Batch `{batch}`, selected {selected_at}. Feature dictionary `{d.version}`; "
        f"selection record `configs/{MODELS_CONFIG.name}`.",
        "",
        "**Library and selection.** XGBoost is the model for every feature set. Within it, the config with the "
        f"highest validation AUPRC is selected; every candidate within {tr.TIE_MARGIN} AUPRC of the best "
        "(absolute difference) counts as tied, and the lowest Brier score among the tied wins. LightGBM, logistic "
        "regression and the base rate are **reference results**: each family's best config is picked by the same "
        "rule and reported here, but never selected and never used downstream.",
        "",
        "CIs are 95% percentile intervals over 1,000 bootstrap resamples of validation trials. "
        "`capture_10` and `capture_20` are the shares of all validation terminations among the 10% and 20% "
        "of trials with the highest scores. The base rate scores every trial the same, so its AUPRC equals "
        "the validation prevalence and its capture equals the fraction taken.",
        "",
        "## Selected model per feature set (XGBoost)",
        "",
    ]
    rows = []
    for set_name, s in summary.items():
        r = s["runs"][tr.PRIMARY_FAMILY]
        b, ci = r.best, s["cis"][tr.PRIMARY_FAMILY]
        rows.append({"feature_set": set_name, "columns": len(s["train"].X.columns),
                     "AUPRC": ci_text(b["auprc"], ci["auprc"]), "AUROC": ci_text(b["auroc"], ci["auroc"]),
                     "Brier": ci_text(b["brier"], ci["brier"]), "log_loss": ci_text(b["log_loss"], ci["log_loss"]),
                     "capture_10": ci_text(b["capture_10"], ci["capture_10"]),
                     "capture_20": ci_text(b["capture_20"], ci["capture_20"]),
                     "tied_candidates": int(tr.tied_with_best(r.candidates["auprc"]).sum())})
    lines += [md_table(pd.DataFrame(rows), {"tied_candidates": "d"}), ""]
    any_s = next(iter(summary.values()))
    lines += [f"Train n = {len(any_s['train'])} (prevalence {any_s['train'].y.mean():.3f}); validation n = "
              f"{len(any_s['val'])} (prevalence {any_s['val'].y.mean():.3f}). `tied_candidates` counts the XGBoost "
              "candidates within the tie margin of the best, the selected one included.", ""]

    lines += ["## Every family, best candidate (reference results beside the selected model)", ""]
    for set_name, s in summary.items():
        rows = [_family_row(f, s["runs"][f], s["cis"][f]) for f in (tr.PRIMARY_FAMILY, *tr.REFERENCE_FAMILIES)]
        lines += [f"### `{set_name}`", "", md_table(pd.DataFrame(rows)), ""]

    lines += ["## Sensitivity of the search", "",
              "Validation AUPRC across all candidates of each family (spread of the search, not uncertainty).", ""]
    rows = []
    for set_name, s in summary.items():
        for f in ("xgb", "lgbm", "logreg"):
            c = s["runs"][f].candidates
            rows.append({"feature_set": set_name, "family": tr.FAMILY_LABELS[f], "candidates": len(c),
                         "AUPRC_min": c["auprc"].min(), "AUPRC_median": c["auprc"].median(),
                         "AUPRC_max": c["auprc"].max(), "Brier_min": c["brier"].min(), "Brier_max": c["brier"].max()})
    lines += [md_table(pd.DataFrame(rows), {"candidates": "d"}), ""]

    lines += ["## Seed variance", "",
              f"The selected XGBoost config and the best LightGBM config of each set, refit with seeds "
              f"{', '.join(map(str, tr.SEEDS))} (seeds affect row and column subsampling; with both off, seeds give "
              "identical models; early stopping is rerun for each seed). Mean (SD) over seeds of the validation "
              "metrics.", ""]
    rows = []
    for set_name, s in summary.items():
        for f in SEEDED_FAMILIES:
            sd = s["seeds"][f]
            row = {"feature_set": set_name, "family": tr.FAMILY_LABELS[f]}
            for m in metrics.METRIC_NAMES:
                row[m] = f"{sd[m].mean():.4f} ({sd[m].std(ddof=1):.4f})"
            row["rounds"] = ", ".join(str(int(x)) for x in sd["n_estimators"])
            seed0 = sd.loc[sd["seed"] == tr.SEARCH_SEED, "auprc"].iloc[0]
            row["seed0_matches_search"] = "yes" if np.isclose(seed0, s["runs"][f].best["auprc"]) else "NO"
            rows.append(row)
    lines += [md_table(pd.DataFrame(rows)), ""]

    lines += render_library_check(analyses["library_check"])
    lines += render_honest_comparison(analyses["honest_comparison"])
    lines += render_decomposition(analyses["decomposition"], summary)

    lines += ["## Selected model by phase", "", "Point metrics within each latest-record phase (validation).", ""]
    for set_name, s in summary.items():
        bp = s["by_phase"][["group", "n", "prevalence", "auroc", "auprc", "brier", "capture_10", "capture_20"]]
        lines += [f"### `{set_name}` (XGBoost)", "", md_table(bp, {"n": ".0f"}), ""]

    lines += ["## Reliability data (uncalibrated)", "",
              "Ten equal-count bins of the selected model's validation score: mean score against the observed "
              "share terminated. Input to the calibration step; nothing is fitted here.", ""]
    for set_name, s in summary.items():
        lines += [f"### `{set_name}` (XGBoost)", "", md_table(s["reliability"], {"bin": "d", "n": "d"}), ""]

    lines += ["## Associations: gain importances", "",
              "Share of total split gain per column, from each model's fit on the train band: the selected XGBoost "
              "model (`total_gain`, the sum over a column's splits) and, as reference, the best LightGBM model "
              "(`gain`, the same quantity). These are associations the fitted model uses, not causes of termination, "
              "and gain favors columns with many split points (counts, durations) over binary ones. Category "
              "features are single columns (both libraries split on their levels natively).", ""]
    for set_name in IMPORTANCE_SETS:
        if set_name not in summary:
            continue
        s = summary[set_name]
        for f in ("xgb", "lgbm"):
            imp = gain_importances(s["runs"][f].model).head(TOP_IMPORTANCES)
            role = "selected" if f == tr.PRIMARY_FAMILY else "reference"
            lines += [f"### `{set_name}`, {tr.FAMILY_LABELS[f]} ({role}; top {TOP_IMPORTANCES})", "",
                      md_table(imp, {"splits": "d"}), ""]
    if "full" in summary:
        tr_full = summary["full"]["train"]
        lines += ["### Enrollment type in train", "",
                  "Termination share in the train band by the latest record's enrollment type. A closed trial's "
                  "record usually shows ACTUAL; ESTIMATED on a closed record means the count was never updated "
                  "to the actual one. Read with the importances above.", "",
                  md_table(train_share_by_level(tr_full, "enrollment_type"), {"trials": "d"}), ""]
        lines += ["### Medians by outcome in train (latest record)", "",
                  "Enrollment and sites in the latest record of a closed trial are the actual figures, written "
                  "after the trial stopped; a trial stopped early records the patients and sites it reached. "
                  "On 2019 registrations enrollment differs between the archive view and the latest record for "
                  "80% of trials and sites for 71% (`docs/drift_2019.md`). This is why both are candidate "
                  "leakage signals, which the near-registration condition is designed to measure.", "",
                  md_table(train_by_outcome(tr_full, [c for c in LEAKAGE_CANDIDATES if c in tr_full.X.columns]),
                           {"trials": "d", "enrollment": ".0f", "number_of_sites": ".0f",
                            "number_of_countries": ".0f", "planned_duration_days": ".0f"}), ""]
    return "\n".join(lines).rstrip() + "\n"


def render_library_check(checks: dict) -> list[str]:
    lines = ["## Library check (XGBoost against LightGBM)", "",
             f"Rule written {an.LIBRARY_CHECK_RULE_DATE}, before any XGBoost result. For `full` and `honest`: the "
             "validation AUPRC difference XGBoost minus LightGBM, each library's selected config at seed 0 on the "
             "same trials, with a paired bootstrap 95% CI (1,000 resamples), and the 5-seed means of both libraries "
             "with their difference. The check is **triggered** only if XGBoost is worse, the paired CI excludes "
             f"zero, the seed means agree in direction, and the seed-mean gap is at least "
             f"{an.LIBRARY_CHECK_MIN_SEED_GAP} AUPRC. A trigger switches nothing: the setup is checked for "
             "comparability and XGBoost stays as recorded until a decision is made.", ""]
    if not checks:
        return lines + ["Not run (needs `full` or `honest`).", ""]
    rows = []
    for set_name, c in checks.items():
        cond = c["conditions"]
        rows.append({"feature_set": set_name, "XGBoost_seed0": f"{c['auprc_xgb_seed0']:.4f}",
                     "LightGBM_seed0": f"{c['auprc_lgbm_seed0']:.4f}",
                     "diff (95% CI)": f"{c['diff_xgb_minus_lgbm']:+.4f} ({c['diff_ci95'][0]:+.4f} to "
                                      f"{c['diff_ci95'][1]:+.4f})",
                     "XGBoost_seed_mean": f"{c['seed_mean_xgb']:.4f}", "LightGBM_seed_mean": f"{c['seed_mean_lgbm']:.4f}",
                     "seed_mean_diff": f"{c['seed_mean_diff_xgb_minus_lgbm']:+.4f}",
                     "xgb_worse": _yn(cond["xgb_worse"]), "ci_excludes_0": _yn(cond["ci_excludes_zero"]),
                     "seed_means_agree": _yn(cond["seed_means_agree"]),
                     "seed_gap>=0.01": _yn(cond["seed_gap_at_least_min"]), "triggered": _yn(c["triggered"]).upper()})
    lines += [md_table(pd.DataFrame(rows)), ""]
    fired = [s for s, c in checks.items() if c["triggered"]]
    lines += [("Triggered for " + ", ".join(f"`{s}`" for s in fired) + ". Nothing is switched; XGBoost stays as "
               "recorded pending a comparability check and a decision.") if fired else
              "Not triggered for any set checked. XGBoost stays the primary library.", ""]
    return lines


def _yn(v: bool) -> str:
    return "yes" if v else "no"


def render_honest_comparison(cmp: dict | None) -> list[str]:
    a, b = an.HONEST_COMPARISON
    lines = [f"## Honest-set comparison (`{a}` against `{b}`)", "",
             f"The selected XGBoost `{a}` and `{b}` models on the same validation trials: metric of `{a}` minus "
             f"metric of `{b}`, with paired bootstrap 95% CIs. For Brier a negative difference favors `{a}`. "
             "Exploratory; reported only, the honest sets don't change.", ""]
    if not cmp:
        return lines + ["Not run (needs both sets).", ""]
    rows = [{"metric": m, f"{a} minus {b}": gap_text(g)} for m, g in cmp.items()]
    return lines + [md_table(pd.DataFrame(rows)), ""]


def render_decomposition(dec: dict | None, summary: dict) -> list[str]:
    lines = ["## Leakage-gap decomposition (validation)", "",
             "The selected XGBoost `full` config refit with its hyperparameters fixed (including the number of "
             "rounds; no new search), once per removed group: enrollment on its own (enrollment and enrollment "
             "type), then, one at a time, the columns of each other dictionary feature group that are in `full` "
             "but not in `honest`. Groups are derived from the feature dictionary. Each reduced model's leakage "
             "gap (1 - 2) is in the development preview (`docs/model_dev_preview.md`). Exploratory.", "",
             NOT_ADDITIVE, ""]
    if not dec:
        return lines + ["Not run (needs `full`).", ""]
    rows = []
    for r in dec["rows"]:
        g = r["group"]
        notes = []
        if g.kept_in_full:
            notes.append(f"{g.kept_in_full} other column(s) of this group are in `honest` and stay")
        if g.in_other_sets:
            notes.append("removed columns are in " + ", ".join(f"`{s}`" for s in g.in_other_sets))
        rows.append({"removed": g.key, "dictionary_group": g.dictionary_group, "columns": len(g.columns),
                     "features": ", ".join(g.features), "notes": "; ".join(notes) or "-"})
    lines += ["### Groups", "", md_table(pd.DataFrame(rows), {"columns": "d"}), ""]
    full = summary[an.DECOMPOSITION_BASE]
    fb, fci = full["runs"]["xgb"].best, full["cis"]["xgb"]
    rows = [{"model": "full (selected)", "columns": len(full["train"].X.columns),
             "AUPRC": ci_text(fb["auprc"], fci["auprc"]), "AUROC": ci_text(fb["auroc"], fci["auroc"]),
             "Brier": ci_text(fb["brier"], fci["brier"]), "AUPRC change vs full": "-", "run": full["runs"]["xgb"].run_id}]
    for r in dec["rows"]:
        b, ci = r["run"].best, r["ci"]
        rows.append({"model": f"full minus {r['group'].key}", "columns": len(r["run"].model.columns),
                     "AUPRC": ci_text(b["auprc"], ci["auprc"]), "AUROC": ci_text(b["auroc"], ci["auroc"]),
                     "Brier": ci_text(b["brier"], ci["brier"]),
                     "AUPRC change vs full": gap_text(r["change_vs_full"]["auprc"]), "run": r["run"].run_id})
    fixed = ", ".join(f"{k}={_fmt(v, '.4g')}" for k, v in dec["config"].items())
    lines += ["### Reduced models on validation", "",
              "`AUPRC change vs full` is the reduced model minus the full model on the same trials, with a paired "
              f"bootstrap 95% CI. Fixed config: {fixed}, n_estimators={dec['rounds']}.", "",
              md_table(pd.DataFrame(rows), {"columns": "d"}), ""]
    return lines

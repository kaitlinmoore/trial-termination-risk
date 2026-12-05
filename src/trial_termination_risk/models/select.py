"""Model selection on validation, seed variance, and the generated validation report.

Called by `train.main` once every run is fitted. For each feature set:

1. **Selection.** The family and hyperparameters with the highest validation AUPRC
   (compared at `train.TIE_DECIMALS` decimals), ties broken by the lower Brier score
   (settled 2026-12-01). Every metric is reported, not only the selection metric.
2. **Seed variance.** The best LightGBM config of the set is refit with seeds 0-4
   (seed 0 reproduces the search run, which is checked) and the mean and SD of each
   validation metric reported. Selection stays with the seed-0 search; whether the
   seed means would change it is reported, not acted on.
3. **Uncertainty.** Bootstrap CIs (1,000 resamples of validation trials) for the best
   candidate of every family; results by phase and reliability-curve data
   (uncalibrated, ten equal-count bins) for the selected model.
4. **Associations.** LightGBM gain importances of the best LightGBM model for `full` and
   `honest`, read from the fit on train. They describe what the fitted model splits on,
   not what causes termination.

Outputs: `configs/models_v1.yaml` (status `selected (exploratory)`, the selection time,
metrics and run ids), written **before** the development preview may run (`preview.py`
refuses otherwise), and `docs/model_dev_results.md`.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import yaml

from trial_termination_risk.features.dictionary import Dictionary
from trial_termination_risk.models import metrics
from trial_termination_risk.models import train as tr
from trial_termination_risk.models.data import ModelData
from trial_termination_risk.paths import CONFIG_DIR, DOCS_DIR

MODELS_CONFIG = CONFIG_DIR / "models_v1.yaml"
RESULTS_DOC = DOCS_DIR / "model_dev_results.md"
SELECTED_STATUS = "selected (exploratory)"
IMPORTANCE_SETS = ("full", "honest")
TOP_IMPORTANCES = 20
LF = chr(10)  # generated files are written with LF line endings on every platform
# Latest-record fields written or rewritten when a trial closes; shown by outcome in train.
LEAKAGE_CANDIDATES = ("enrollment", "number_of_sites", "number_of_countries", "planned_duration_days")


def choose(runs: dict[str, tr.Run]) -> str:
    """The family whose best candidate wins under the selection rule."""
    fams = list(runs)
    keys = [tr.selection_key(runs[f].best["auprc"], runs[f].best["brier"]) for f in fams]
    return fams[int(min(range(len(fams)), key=lambda i: keys[i]))]


def seed_refits(train: ModelData, val: ModelData, d: Dictionary, run: tr.Run, batch: str) -> pd.DataFrame:
    """Refit the run's best LightGBM config over `train.SEEDS`; one row of validation metrics per seed."""
    config = {k: v for k, v in run.model.params.items() if k != "n_estimators"}
    rows = []
    for seed in tr.SEEDS:
        seeded = tr.run_family("lgbm", train, val, d, batch, seed=seed, configs=[config], tag=f"_seed{seed}")
        tr.save_run(seeded, train, d, {"seed_refit_of": run.run_id})
        rows.append({"seed": seed, "run_id": seeded.run_id, **seeded.best[list(metrics.METRIC_NAMES)].to_dict(),
                     "n_estimators": seeded.model.params["n_estimators"]})
    return pd.DataFrame(rows)


def seed_mean_winner(s: dict) -> str:
    """The family the rule would pick if LightGBM were judged on its 5-seed mean (logreg has no seed)."""
    lg, gb = s["runs"]["logreg"].best, s["seeds"]
    keys = {"logreg": tr.selection_key(lg["auprc"], lg["brier"]),
            "lgbm": tr.selection_key(gb["auprc"].mean(), gb["brier"].mean())}
    return min(keys, key=keys.get)


def seed_mean_flips(summary: dict) -> list[str]:
    """Sets whose selected family would differ under `seed_mean_winner`."""
    return [f"`{n}` ({s['family']} to {seed_mean_winner(s)})" for n, s in summary.items()
            if seed_mean_winner(s) != s["family"]]


def train_by_outcome(train: ModelData, columns: list[str]) -> pd.DataFrame:
    """Train-band medians of numeric columns by outcome (to read a large importance)."""
    frame = train.X[columns].astype("Float64").astype(float)
    frame["outcome"] = np.where(train.y.to_numpy() == 1, "terminated", "completed")
    out = frame.groupby("outcome")[columns].median().reset_index()
    out.insert(1, "trials", frame.groupby("outcome").size().to_numpy())
    return out


def gain_importances(model: tr.FittedModel) -> pd.DataFrame:
    booster = model.estimator.booster_
    gain = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    out = pd.DataFrame({"column": booster.feature_name(), "gain_share": gain / gain.sum(), "splits": splits})
    return out.sort_values("gain_share", ascending=False).reset_index(drop=True)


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


def select_and_report(results: dict[str, tuple[ModelData, ModelData, dict[str, tr.Run]]], d: Dictionary,
                      batch: str) -> dict:
    """Select per feature set, refit seeds, write models_v1.yaml and docs/model_dev_results.md."""
    summary: dict = {}
    for set_name, (train, val, runs) in results.items():
        family = choose(runs)
        cis = {f: metrics.bootstrap_ci(r.val_scores["y"], r.val_scores["p"]) for f, r in runs.items()}
        seeds = seed_refits(train, val, d, runs["lgbm"], batch)
        sel = runs[family]
        summary[set_name] = {
            "train": train, "val": val, "runs": runs, "family": family, "cis": cis, "seeds": seeds,
            "by_phase": metrics.by_group(sel.val_scores["y"], sel.val_scores["p"], val.meta["phase"]),
            "reliability": metrics.reliability(sel.val_scores["y"], sel.val_scores["p"]),
        }
        print(f"{set_name}: selected {family} ({sel.run_id})", flush=True)

    selected_at = datetime.now(UTC).isoformat(timespec="seconds")
    write_config(summary, batch, selected_at, d)
    RESULTS_DOC.write_text(render(summary, batch, selected_at, d), encoding="utf-8", newline=LF)
    print(f"Wrote {MODELS_CONFIG} and {RESULTS_DOC}")
    return summary


def write_config(summary: dict, batch: str, selected_at: str, d: Dictionary) -> None:
    selected = {}
    seed_variance = {}
    for set_name, s in summary.items():
        run = s["runs"][s["family"]]
        best = run.best
        selected[set_name] = {
            "family": s["family"],
            "run_id": run.run_id,
            "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in run.model.params.items()},
            "validation": {m: round(float(best[m]), 4) for m in metrics.METRIC_NAMES},
            "validation_ci95": {m: [round(x, 4) for x in s["cis"][s["family"]][m]] for m in metrics.METRIC_NAMES},
            "n_validation": int(best["n"]),
            "candidate_runs": {f: r.run_id for f, r in s["runs"].items()},
        }
        sd = s["seeds"]
        seed_variance[set_name] = {
            "lgbm_run": s["runs"]["lgbm"].run_id,
            "seeds": list(tr.SEEDS),
            "seed_runs": list(sd["run_id"]),
            "mean": {m: round(float(sd[m].mean()), 4) for m in metrics.METRIC_NAMES},
            "sd": {m: round(float(sd[m].std(ddof=1)), 4) for m in metrics.METRIC_NAMES},
            "family_if_lgbm_judged_on_seed_mean": seed_mean_winner(s),
        }
    config = {
        "version": "models_v1",
        "status": SELECTED_STATUS,
        "selected_at_utc": selected_at,
        "batch": batch,
        "git": tr.git_commit(),
        "data": tr.data_versions(d),
        "selection_rule": {
            "metric": "validation AUPRC (latest view, validation band 2015-2016)",
            "tie_break": "lower Brier score",
            "tie_definition": f"AUPRC equal at {tr.TIE_DECIMALS} decimals (proposed)",
            "settled": "2026-12-01",
        },
        "families": {f: tr.search_space(f) for f in tr.FAMILIES},
        "preprocessing": {
            "status": "proposed",
            "negative_planned_duration": "set to null, then handled as missing (proposed)",
            "logreg": "one-hot categories seen in train (unseen levels encode as zeros); booleans as 0/1; "
                      "integer features log1p, then median imputation with missing indicators, then standard "
                      "scaling; float features median imputation with indicators, then scaling; fitted on train",
            "lgbm": "native nulls; category features as pandas categoricals with the dictionary's levels",
        },
        "selected": selected,
        "seed_variance": seed_variance,
    }
    header = (
        "# RQ1 model selection, version 1. Generated by trial_termination_risk.models.train; do not edit\n"
        "# by hand. Exploratory: selected on the validation band (latest view) by AUPRC with a Brier\n"
        "# tie-break. Read by models/preview.py, which refuses to run unless status is\n"
        f"# '{SELECTED_STATUS}'. Calibration and tier cut points are a later step.\n"
    )
    MODELS_CONFIG.write_text(header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
                             encoding="utf-8", newline=LF)


def load_models_config() -> dict:
    return yaml.safe_load(MODELS_CONFIG.read_text(encoding="utf-8"))


def render(summary: dict, batch: str, selected_at: str, d: Dictionary) -> str:
    lines = [
        "# RQ1 models on validation (generated)",
        "",
        "Generated by `trial_termination_risk.models.train`; do not edit by hand. **Exploratory.** "
        "Models are trained on the train band (registered 2008-2014) and scored on the validation band "
        "(2015-2016), both on the latest record, RQ1-eligible trials only (completed or terminated). "
        "No held-out trial is loaded or scored. Probabilities are uncalibrated (calibration is a later "
        f"step). Selection: validation AUPRC, compared at {tr.TIE_DECIMALS} decimals, ties broken by Brier "
        f"score. Batch `{batch}`, selected {selected_at}. Feature dictionary `{d.version}`.",
        "",
        "CIs are 95% percentile intervals over 1,000 bootstrap resamples of validation trials. "
        "`capture_10` and `capture_20` are the shares of all validation terminations among the 10% and 20% "
        "of trials with the highest scores. The base rate scores every trial the same, so its AUPRC equals "
        "the validation prevalence and its capture equals the fraction taken.",
        "",
        "## Selected model per feature set",
        "",
    ]
    rows = []
    for set_name, s in summary.items():
        b, ci = s["runs"][s["family"]].best, s["cis"][s["family"]]
        rows.append({"feature_set": set_name, "columns": len(s["train"].X.columns), "family": s["family"],
                     "AUPRC": ci_text(b["auprc"], ci["auprc"]), "AUROC": ci_text(b["auroc"], ci["auroc"]),
                     "Brier": ci_text(b["brier"], ci["brier"]), "log_loss": ci_text(b["log_loss"], ci["log_loss"]),
                     "capture_10": ci_text(b["capture_10"], ci["capture_10"]),
                     "capture_20": ci_text(b["capture_20"], ci["capture_20"])})
    lines += [md_table(pd.DataFrame(rows)), ""]
    any_s = next(iter(summary.values()))
    lines += [f"Train n = {len(any_s['train'])} (prevalence {any_s['train'].y.mean():.3f}); validation n = "
              f"{len(any_s['val'])} (prevalence {any_s['val'].y.mean():.3f}).", ""]

    lines += ["## Every family, best candidate", ""]
    for set_name, s in summary.items():
        rows = []
        for f, r in s["runs"].items():
            b, ci = r.best, s["cis"][f]
            params = ", ".join(f"{k}={_fmt(v, '.4g')}" for k, v in r.model.params.items()) or "-"
            rows.append({"family": f, "selected": "yes" if f == s["family"] else "",
                         "AUPRC": ci_text(b["auprc"], ci["auprc"]), "AUROC": ci_text(b["auroc"], ci["auroc"]),
                         "Brier": ci_text(b["brier"], ci["brier"]), "log_loss": f"{b['log_loss']:.4f}",
                         "capture_10": f"{b['capture_10']:.3f}", "capture_20": f"{b['capture_20']:.3f}",
                         "params": params, "run": r.run_id})
        lines += [f"### `{set_name}`", "", md_table(pd.DataFrame(rows)), ""]

    lines += ["## Sensitivity of the search", "",
              "Validation AUPRC across all candidates of each family (spread of the search, not uncertainty).", ""]
    rows = []
    for set_name, s in summary.items():
        for f in ("logreg", "lgbm"):
            c = s["runs"][f].candidates
            rows.append({"feature_set": set_name, "family": f, "candidates": len(c), "AUPRC_min": c["auprc"].min(),
                         "AUPRC_median": c["auprc"].median(), "AUPRC_max": c["auprc"].max(),
                         "Brier_min": c["brier"].min(), "Brier_max": c["brier"].max()})
    lines += [md_table(pd.DataFrame(rows), {"candidates": "d"}), ""]

    lines += ["## LightGBM seed variance", "",
              f"The best LightGBM config of each set refit with seeds {', '.join(map(str, tr.SEEDS))} "
              "(seed affects row and column subsampling; with both off, seeds give identical models). "
              "Mean (SD) over seeds of the validation metrics.", ""]
    rows = []
    for set_name, s in summary.items():
        sd = s["seeds"]
        row = {"feature_set": set_name}
        for m in metrics.METRIC_NAMES:
            row[m] = f"{sd[m].mean():.4f} ({sd[m].std(ddof=1):.4f})"
        row["rounds"] = ", ".join(str(int(x)) for x in sd["n_estimators"])
        seed0 = sd.loc[sd["seed"] == tr.SEARCH_SEED, "auprc"].iloc[0]
        row["seed0_matches_search"] = "yes" if np.isclose(seed0, s["runs"]["lgbm"].best["auprc"]) else "NO"
        rows.append(row)
    lines += [md_table(pd.DataFrame(rows)), ""]
    flips = seed_mean_flips(summary)
    lines += [("If LightGBM were judged on its seed mean instead of seed 0, selection would change for: "
               + ", ".join(flips) + ". Selection stays with the seed-0 search (the rule as settled); "
               "this is reported for review.") if flips else
              "Selection does not change if LightGBM is judged on its seed mean instead of seed 0.", ""]

    lines += ["## Selected model by phase", "", "Point metrics within each latest-record phase (validation).", ""]
    for set_name, s in summary.items():
        bp = s["by_phase"][["group", "n", "prevalence", "auroc", "auprc", "brier", "capture_10", "capture_20"]]
        lines += [f"### `{set_name}` ({s['family']})", "", md_table(bp, {"n": ".0f"}), ""]

    lines += ["## Reliability data (uncalibrated)", "",
              "Ten equal-count bins of the selected model's validation score: mean score against the observed "
              "share terminated. Input to the calibration step; nothing is fitted here.", ""]
    for set_name, s in summary.items():
        lines += [f"### `{set_name}` ({s['family']})", "", md_table(s["reliability"], {"bin": "d", "n": "d"}), ""]

    lines += ["## Associations: LightGBM gain importances", "",
              "Share of total split gain per column in the best LightGBM model of each set, from its fit on the "
              "train band. These are associations the fitted model uses, not causes of termination, and gain "
              "favors columns with many split points (counts, durations) over binary ones. Category features "
              "are single columns (LightGBM splits on their levels natively).", ""]
    for set_name in IMPORTANCE_SETS:
        if set_name not in summary:
            continue
        s = summary[set_name]
        imp = gain_importances(s["runs"]["lgbm"].model).head(TOP_IMPORTANCES)
        lines += [f"### `{set_name}` (top {TOP_IMPORTANCES}; selected family: {s['family']})", "",
                  md_table(imp, {"splits": "d"}), ""]
    if "full" in summary:
        tr_full = summary["full"]["train"]
        lines += ["### Enrollment type in train", "",
                  "Termination share in the train band by the latest record's enrollment type. A closed trial's "
                  "record usually shows ACTUAL; ESTIMATED on a closed record means the count was never updated "
                  "to the actual one. Read with the importance above.", "",
                  md_table(train_share_by_level(tr_full, "enrollment_type"), {"trials": "d"}), ""]
        lines += ["### Medians by outcome in train (latest record)", "",
                  "Enrollment and sites in the latest record of a closed trial are the actual figures, written "
                  "after the trial stopped; a trial stopped early records the patients and sites it reached. "
                  "On 2019 registrations enrollment differs between the archive view and the latest record for "
                  "80% of trials and sites for 71% (`docs/drift_2019.md`). This is why both are candidate "
                  "leakage signals, which the at-registration condition is designed to measure.", "",
                  md_table(train_by_outcome(tr_full, [c for c in LEAKAGE_CANDIDATES if c in tr_full.X.columns]),
                           {"trials": "d", "enrollment": ".0f", "number_of_sites": ".0f",
                            "number_of_countries": ".0f", "planned_duration_days": ".0f"}), ""]
    return "\n".join(lines).rstrip() + "\n"

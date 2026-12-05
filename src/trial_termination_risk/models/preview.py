"""Development preview: the three held-out conditions, rehearsed on resolved 2019 registrations.

Usage:
    uv run python -m trial_termination_risk.models.preview

Runs only after selection is fixed: it refuses unless `configs/models_v2.yaml` has status
`selected (exploratory)` and is committed unchanged, so the commit that records the
selection precedes the preview's output in history. The preview's time and the
selection commit are written at the top of `docs/model_dev_preview.md`.

Conditions, all on the same trials (drift_dev, registered 2019, completed or terminated
in the pinned snapshot, with a row in both feature tables):
1. **published-style**: the `full` model on the latest record;
2. **near registration** (named "at registration" before 2026-12-05): the same model on
   the archive view, a copy taken a median of 22 days after registration for drift_dev
   trials (29 for held-out; `docs/archive_matching.md`), not the record as submitted;
3. **honest**: the `honest` model on the archive view.
Each condition is scored with XGBoost (the selected models, primary) and LightGBM (the
best LightGBM configs, reference), so the preview shows whether the leakage gap (1 - 2)
is of similar size under both libraries. The leakage-gap decomposition's reduced `full`
models (XGBoost) are scored on both views too, for their own gaps.

Gaps are paired: each bootstrap resample draws one set of trials and scores every
condition on it; a difference between two gaps (library against library, reduced
model against full) uses one resample for all four score vectors. The preview is
exploratory and is never used for selection: about 78% of 2019 registrations have
resolved, and the resolved ones lean toward short trials (terminations resolve early),
so its prevalence and metrics are not those the held-out band will show.
"""

from __future__ import annotations

import argparse
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from trial_termination_risk.data.cohort_table import cohort_table_path
from trial_termination_risk.data.split import load_split
from trial_termination_risk.features.dictionary import Dictionary, load_dictionary
from trial_termination_risk.models import metrics
from trial_termination_risk.models import train as tr
from trial_termination_risk.models.data import ModelData, load_labels, load_preview
from trial_termination_risk.models.select import (
    LF,
    MODELS_CONFIG,
    NOT_ADDITIVE,
    SELECTED_STATUS,
    ci_text,
    gap_text,
    load_models_config,
    md_table,
)
from trial_termination_risk.paths import DOCS_DIR, REPO_ROOT

PREVIEW_DOC = DOCS_DIR / "model_dev_preview.md"
LIBRARIES = ("xgb", "lgbm")  # primary first


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    set_name: str
    view: str


CONDITIONS = (
    Condition("published_style", "1. published-style: full model, latest record", "full", "latest"),
    Condition("near_registration", "2. near registration: full model, archive view", "full", "archive"),
    Condition("honest", "3. honest: honest model, archive view", "honest", "archive"),
)
# Paired gaps reported: (minuend, subtrahend, what it measures).
GAPS = (
    ("published_style", "near_registration", "leakage gap (1 - 2: same model, latest minus archive)"),
    ("published_style", "honest", "published-style minus honest (1 - 3)"),
    ("honest", "near_registration", "honest minus the full model near registration (3 - 2)"),
)
LEAKAGE_GAP = GAPS[0]
GAP_METRICS_SHORT = ("auprc", "auroc", "brier")


class SelectionNotFixed(RuntimeError):
    """The preview needs a committed, selected models_v2.yaml."""


def check_selection(config: dict) -> None:
    if config.get("status") != SELECTED_STATUS or not config.get("selected_at_utc"):
        raise SelectionNotFixed(f"{MODELS_CONFIG.name} is not '{SELECTED_STATUS}'; run models.train first")
    sets = sorted({c.set_name for c in CONDITIONS})
    missing = [s for s in sets if s not in config.get("selected", {})]
    if missing:
        raise SelectionNotFixed(f"no selected model for {missing}")
    if any(config["selected"][s].get("family") != tr.PRIMARY_FAMILY for s in sets):
        raise SelectionNotFixed(f"selected models must be {tr.PRIMARY_FAMILY}")
    missing_ref = [s for s in sets if "lgbm" not in config.get("reference", {}).get(s, {})]
    if missing_ref:
        raise SelectionNotFixed(f"no LightGBM reference run for {missing_ref}")


def selection_commit() -> str:
    """The commit that last changed models_v2.yaml; refuses if the file has uncommitted changes."""
    rel = MODELS_CONFIG.relative_to(REPO_ROOT).as_posix()
    status = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=REPO_ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    if status:
        raise SelectionNotFixed(f"{rel} has uncommitted changes; commit the selection before the preview")
    commit = subprocess.run(["git", "log", "-1", "--format=%H %cI", "--", rel], cwd=REPO_ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    if not commit:
        raise SelectionNotFixed(f"{rel} is not committed")
    return commit


def check_paired(datas: dict[str, ModelData]) -> tuple[np.ndarray, np.ndarray]:
    """Every condition must hold the same trials, in the same order, with the same labels."""
    ids = labels = None
    for key, data in datas.items():
        these = data.meta["nct_id"].to_numpy()
        if ids is None:
            ids, labels = these, data.y.to_numpy()
            continue
        if len(these) != len(ids) or (these != ids).any():
            raise ValueError(f"condition {key} scores different trials")
        if (data.y.to_numpy() != labels).any():
            raise ValueError(f"condition {key} has different labels for the same trials")
    return ids, labels


def run_ids(config: dict, library: str) -> dict[str, str]:
    """Run id per feature set for one library: the selected XGBoost runs, or the LightGBM reference runs."""
    sets = {c.set_name for c in CONDITIONS}
    if library == tr.PRIMARY_FAMILY:
        return {s: config["selected"][s]["run_id"] for s in sets}
    return {s: config["reference"][s][library]["run_id"] for s in sets}


def col(library: str, key: str) -> str:
    return f"{library}__{key}"


def score_conditions(config: dict, d: Dictionary) -> tuple[pd.DataFrame, dict[str, ModelData]]:
    """Scores per trial for every library and condition, plus the decomposition models on both views."""
    datas = {c.key: load_preview(c.view, c.set_name, d=d) for c in CONDITIONS}
    ids, y = check_paired(datas)
    scores = pd.DataFrame({"nct_id": ids, "y": y})
    for lib in LIBRARIES:
        models = {s: tr.load_model(r) for s, r in run_ids(config, lib).items()}
        for c in CONDITIONS:
            if models[c.set_name].family != lib:
                raise ValueError(f"run for {c.set_name} is {models[c.set_name].family}, expected {lib}")
            scores[col(lib, c.key)] = models[c.set_name].predict(datas[c.key].X, d)
    dec = config.get("decomposition") or {}
    for key, rec in (dec.get("runs") or {}).items():
        m = tr.load_model(rec["run_id"])
        scores[col("xgb", f"latest_minus_{key}")] = m.predict(datas["published_style"].X, d)
        scores[col("xgb", f"archive_minus_{key}")] = m.predict(datas["near_registration"].X, d)
    return scores, datas


def leakage_gap_difference(y, scores: pd.DataFrame, a: str, b: str, c: str, e: str) -> dict:
    """(m(a) - m(b)) - (m(c) - m(e)) on the same trials, one paired resample for all four."""
    return metrics.paired_bootstrap_contrast(y, [scores[a].to_numpy(), scores[b].to_numpy(),
                                                 scores[c].to_numpy(), scores[e].to_numpy()], [1, -1, -1, 1])


def render(scores: pd.DataFrame, config: dict, commit: str, ran_at: str, n_resolved: int, n_drift_dev: int,
           datas: dict[str, ModelData]) -> str:
    y = scores["y"].to_numpy()
    xgb_ids, lgbm_ids = run_ids(config, "xgb"), run_ids(config, "lgbm")
    lines = [
        "# Development preview of the three conditions on 2019 registrations (generated)",
        "",
        "Generated by `trial_termination_risk.models.preview`; do not edit by hand.",
        "",
        "> **Exploratory pipeline rehearsal, not a result.** Scored on drift_dev trials (registered 2019, "
        "outside every modeling band), never on held-out trials, and never used for model selection. "
        f"Only {n_resolved} of {n_drift_dev} drift_dev trials ({n_resolved / n_drift_dev:.0%}) have resolved "
        "(completed or terminated) in the pinned snapshot, and resolved trials lean toward short ones because "
        "terminations resolve early. The prevalence and every metric below are therefore not what the held-out "
        "band (2017-2018) will show, and the gaps here are a rehearsal of the computation, not estimates of them. "
        "Probabilities are uncalibrated.",
        "",
        f"- Preview ran {ran_at}, after selection was fixed: `configs/{MODELS_CONFIG.name}` status "
        f"`{config['status']}`, selected {config['selected_at_utc']}, last committed in `{commit.split()[0][:12]}` "
        f"({commit.split()[1]}).",
        f"- XGBoost (selected, primary): `full` `{xgb_ids['full']}`, `honest` `{xgb_ids['honest']}`. "
        f"LightGBM (reference): `full` `{lgbm_ids['full']}`, `honest` `{lgbm_ids['honest']}`. All trained on the "
        "train band, latest record.",
        f"- Trials: {len(scores)} resolved drift_dev trials with both views (of {n_resolved} resolved); "
        f"terminated {int(y.sum())} (prevalence {y.mean():.3f}). The same trials in every condition, library and "
        "reduced model.",
        "- Condition 2, near registration, scores the archive copy: for drift_dev trials a median of 22 days after "
        "registration (p90 40; `docs/archive_matching.md`), after registry review and any edits in that time, not "
        "the record as submitted.",
        "",
        "CIs are 95% percentile intervals over 1,000 bootstrap resamples of trials. In every gap table a gap is "
        "the first condition's metric minus the second's on the same trials, with a paired bootstrap CI; for Brier "
        "score and log loss a negative gap means the first condition scores better.",
        "",
    ]
    for lib in LIBRARIES:
        role = "selected, primary" if lib == tr.PRIMARY_FAMILY else "reference"
        rows = []
        for c in CONDITIONS:
            p = scores[col(lib, c.key)].to_numpy()
            pm, ci = metrics.point_metrics(y, p), metrics.bootstrap_ci(y, p)
            rows.append({"condition": c.label, "n": len(datas[c.key]), "mean_score": f"{pm['mean_score']:.3f}",
                         **{m: ci_text(pm[m], ci[m]) for m in metrics.METRIC_NAMES}})
        lines += [f"## Conditions: {tr.FAMILY_LABELS[lib]} ({role})", "", md_table(pd.DataFrame(rows)), ""]
        rows = []
        for a, b, what in GAPS:
            gaps = metrics.paired_bootstrap_gap(y, scores[col(lib, a)].to_numpy(), scores[col(lib, b)].to_numpy())
            for m in metrics.METRIC_NAMES:
                g = gaps[m]
                rows.append({"comparison": what, "metric": m, "gap": f"{g['gap']:+.4f}",
                             "ci95": f"{g['low']:+.4f} to {g['high']:+.4f}"})
        lines += [f"### Paired gaps: {tr.FAMILY_LABELS[lib]}", "", md_table(pd.DataFrame(rows)), ""]

    a, b, _ = LEAKAGE_GAP
    diff = leakage_gap_difference(y, scores, col("xgb", a), col("xgb", b), col("lgbm", a), col("lgbm", b))
    lines += ["## Leakage gap under both libraries", "",
              "The leakage gap (1 - 2) of XGBoost minus that of LightGBM, on the same trials, with a paired CI from "
              "one resample of all four score vectors per draw. A difference near zero means the gap is of similar "
              "size under both libraries.", ""]
    rows = []
    for m in metrics.METRIC_NAMES:
        gx = metrics.paired_bootstrap_gap(y, scores[col("xgb", a)].to_numpy(), scores[col("xgb", b)].to_numpy())[m]
        gl = metrics.paired_bootstrap_gap(y, scores[col("lgbm", a)].to_numpy(), scores[col("lgbm", b)].to_numpy())[m]
        rows.append({"metric": m, "XGBoost gap": gap_text(gx), "LightGBM gap": gap_text(gl),
                     "XGBoost minus LightGBM": gap_text(diff[m])})
    lines += [md_table(pd.DataFrame(rows)), ""]

    lines += ["## Score shift between views", "",
              "How far the full model's score moves when the same trial is read from the archive view instead "
              "of the latest record.", ""]
    rows = []
    for lib in LIBRARIES:
        shift = scores[col(lib, "published_style")] - scores[col(lib, "near_registration")]
        rows.append({"library": tr.FAMILY_LABELS[lib], "trials": len(shift),
                     "score_changed": int((shift.abs() > 1e-12).sum()),
                     "median_abs_shift": float(shift.abs().median()), "p90_abs_shift": float(shift.abs().quantile(0.9)),
                     "mean_shift_latest_minus_archive": float(shift.mean()),
                     "mean_shift_terminated": float(shift[scores["y"] == 1].mean()),
                     "mean_shift_completed": float(shift[scores["y"] == 0].mean())})
    lines += [md_table(pd.DataFrame(rows), {"trials": "d", "score_changed": "d", "median_abs_shift": ".4f",
                                            "p90_abs_shift": ".4f", "mean_shift_latest_minus_archive": "+.4f",
                                            "mean_shift_terminated": "+.4f", "mean_shift_completed": "+.4f"}), ""]
    lines += render_decomposition(scores, config, y)
    return "\n".join(lines).rstrip() + "\n"


def render_decomposition(scores: pd.DataFrame, config: dict, y: np.ndarray) -> list[str]:
    dec = config.get("decomposition") or {}
    runs = dec.get("runs") or {}
    lines = ["## Leakage-gap decomposition", "",
             "The selected XGBoost `full` config refit without one feature group at a time (fixed hyperparameters, "
             "no new search; groups and validation metrics in `docs/model_dev_results.md`), each scored on both "
             "views of the same trials. For each reduced model: its leakage gap (1 - 2, latest minus archive) with "
             "a paired CI, next to the full model's, and the change in the gap from the full model (reduced gap "
             "minus full gap, paired over all four score vectors). A negative change in the AUPRC gap means the "
             "gap shrinks without the group. Exploratory.", "",
             NOT_ADDITIVE, ""]
    if not runs:
        return lines + ["No decomposition runs in the selection record.", ""]
    a, b, _ = LEAKAGE_GAP
    full_gaps = metrics.paired_bootstrap_gap(y, scores[col("xgb", a)].to_numpy(), scores[col("xgb", b)].to_numpy())
    rows = [{"model": "full (selected)", "removed_columns": 0,
             **{f"{m} gap": gap_text(full_gaps[m]) for m in GAP_METRICS_SHORT}, "AUPRC gap change vs full": "-"}]
    for key, rec in runs.items():
        lat, arc = col("xgb", f"latest_minus_{key}"), col("xgb", f"archive_minus_{key}")
        gaps = metrics.paired_bootstrap_gap(y, scores[lat].to_numpy(), scores[arc].to_numpy())
        change = leakage_gap_difference(y, scores, lat, arc, col("xgb", a), col("xgb", b))
        rows.append({"model": f"full minus {key}", "removed_columns": len(rec["removed_columns"]),
                     **{f"{m} gap": gap_text(gaps[m]) for m in GAP_METRICS_SHORT},
                     "AUPRC gap change vs full": gap_text(change["auprc"])})
    return lines + [md_table(pd.DataFrame(rows), {"removed_columns": "d"}), ""]


def main() -> None:
    argparse.ArgumentParser(description="Score the three conditions on resolved drift_dev trials.").parse_args()
    config = load_models_config()
    check_selection(config)
    commit = selection_commit()
    ran_at = datetime.now(UTC).isoformat(timespec="seconds")
    if ran_at <= config["selected_at_utc"]:
        raise SelectionNotFixed("preview clock is not after the selection time")
    d = load_dictionary()
    scores, datas = score_conditions(config, d)
    all_dev = load_labels(["drift_dev"], label="primary")  # resolved drift_dev trials (non-null label)
    n_drift_dev = len(pd.read_parquet(cohort_table_path(load_split().snapshot_date), columns=["nct_id"],
                                      filters=[("role", "==", "drift_dev")]))
    out = tr.models_dir() / f"preview_{ran_at.replace(':', '').replace('-', '')}"
    out.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out / "scores.parquet", index=False)
    PREVIEW_DOC.write_text(render(scores, config, commit, ran_at, len(all_dev), n_drift_dev, datas),
                           encoding="utf-8", newline=LF)
    print(f"Wrote {PREVIEW_DOC} and {out / 'scores.parquet'}")


if __name__ == "__main__":
    main()

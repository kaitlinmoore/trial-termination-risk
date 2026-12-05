"""Development preview: the three held-out conditions, rehearsed on resolved 2019 registrations.

Usage:
    uv run python -m trial_termination_risk.models.preview

Runs only after selection is fixed: it refuses unless `configs/models_v1.yaml` has status
`selected (exploratory)` and is committed unchanged, so the commit that records the
selection precedes the preview's output in history. The preview's time and the
selection commit are written at the top of `docs/model_dev_preview.md`.

Conditions, all on the same trials (drift_dev, registered 2019, completed or terminated
in the pinned snapshot, with a row in both feature tables):
1. **published-style**: the selected `full` model on the latest record;
2. **at registration**: the same model on the archive view;
3. **honest**: the selected `honest` model on the archive view.
Gaps are paired: each bootstrap resample draws one set of trials and scores every
condition on it. The preview is exploratory and is never used for selection: about 78%
of 2019 registrations have resolved, and the resolved ones lean toward short trials
(terminations resolve early), so its prevalence and metrics are not those the held-out
band will show.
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
    SELECTED_STATUS,
    ci_text,
    load_models_config,
    md_table,
)
from trial_termination_risk.paths import DOCS_DIR, REPO_ROOT

PREVIEW_DOC = DOCS_DIR / "model_dev_preview.md"


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    set_name: str
    view: str


CONDITIONS = (
    Condition("published_style", "1. published-style: full model, latest record", "full", "latest"),
    Condition("at_registration", "2. at registration: full model, archive view", "full", "archive"),
    Condition("honest", "3. honest: honest model, archive view", "honest", "archive"),
)
# Paired gaps reported: (minuend, subtrahend, what it measures).
GAPS = (
    ("published_style", "at_registration", "leakage gap (same model, latest minus archive)"),
    ("published_style", "honest", "published-style minus honest"),
    ("honest", "at_registration", "honest minus the full model at registration"),
)


class SelectionNotFixed(RuntimeError):
    """The preview needs a committed, selected models_v1.yaml."""


def check_selection(config: dict) -> None:
    if config.get("status") != SELECTED_STATUS or not config.get("selected_at_utc"):
        raise SelectionNotFixed(f"{MODELS_CONFIG.name} is not '{SELECTED_STATUS}'; run models.train first")
    missing = [c.set_name for c in CONDITIONS if c.set_name not in config.get("selected", {})]
    if missing:
        raise SelectionNotFixed(f"no selected model for {sorted(set(missing))}")


def selection_commit() -> str:
    """The commit that last changed models_v1.yaml; refuses if the file has uncommitted changes."""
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


def score_conditions(config: dict, d: Dictionary) -> tuple[pd.DataFrame, dict[str, ModelData]]:
    """Scores per trial for every condition, with the selected models from models_v1.yaml."""
    models = {s: tr.load_model(config["selected"][s]["run_id"]) for s in {c.set_name for c in CONDITIONS}}
    datas = {c.key: load_preview(c.view, c.set_name, d=d) for c in CONDITIONS}
    ids, y = check_paired(datas)
    scores = pd.DataFrame({"nct_id": ids, "y": y})
    for c in CONDITIONS:
        scores[c.key] = models[c.set_name].predict(datas[c.key].X, d)
    return scores, datas


def render(scores: pd.DataFrame, config: dict, commit: str, ran_at: str, n_resolved: int, n_drift_dev: int,
           datas: dict[str, ModelData]) -> str:
    y = scores["y"].to_numpy()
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
        "band (2017-2018) will show, and the gap here is a rehearsal of the computation, not an estimate of it. "
        "Probabilities are uncalibrated.",
        "",
        f"- Preview ran {ran_at}, after selection was fixed: `configs/models_v1.yaml` status "
        f"`{config['status']}`, selected {config['selected_at_utc']}, last committed in `{commit.split()[0][:12]}` "
        f"({commit.split()[1]}).",
        f"- Selected models: `full` = {config['selected']['full']['family']} "
        f"(`{config['selected']['full']['run_id']}`), `honest` = {config['selected']['honest']['family']} "
        f"(`{config['selected']['honest']['run_id']}`). Both trained on the train band, latest record.",
        f"- Trials: {len(scores)} resolved drift_dev trials with both views (of {n_resolved} resolved); "
        f"terminated {int(y.sum())} (prevalence {y.mean():.3f}).",
        "",
        "## Conditions",
        "",
        "Same trials in every condition. CIs are 95% percentile intervals over 1,000 bootstrap resamples.",
        "",
    ]
    rows = []
    for c in CONDITIONS:
        p = scores[c.key].to_numpy()
        pm, ci = metrics.point_metrics(y, p), metrics.bootstrap_ci(y, p)
        rows.append({"condition": c.label, "n": len(datas[c.key]), "mean_score": f"{pm['mean_score']:.3f}",
                     **{m: ci_text(pm[m], ci[m]) for m in metrics.METRIC_NAMES}})
    lines += [md_table(pd.DataFrame(rows)), ""]
    lines += ["## Paired gaps", "",
              "Metric of the first condition minus the second, on the same trials, with a paired bootstrap CI. "
              "For Brier score and log loss a negative gap means the first condition scores better.", ""]
    rows = []
    for a, b, what in GAPS:
        gaps = metrics.paired_bootstrap_gap(y, scores[a].to_numpy(), scores[b].to_numpy())
        for m in metrics.METRIC_NAMES:
            g = gaps[m]
            rows.append({"comparison": what, "metric": m, "gap": f"{g['gap']:+.4f}",
                         "ci95": f"{g['low']:+.4f} to {g['high']:+.4f}"})
    lines += [md_table(pd.DataFrame(rows)), ""]
    lines += ["## Score shift between views", "",
              "How far the full model's score moves when the same trial is read from the archive view instead "
              "of the latest record.", ""]
    shift = scores["published_style"] - scores["at_registration"]
    lines += [md_table(pd.DataFrame([{
        "trials": len(shift), "score_changed": int((shift.abs() > 1e-12).sum()),
        "median_abs_shift": float(shift.abs().median()), "p90_abs_shift": float(shift.abs().quantile(0.9)),
        "mean_shift_latest_minus_archive": float(shift.mean()),
        "mean_shift_terminated": float(shift[scores["y"] == 1].mean()),
        "mean_shift_completed": float(shift[scores["y"] == 0].mean()),
    }]), {"trials": "d", "score_changed": "d", "median_abs_shift": ".4f", "p90_abs_shift": ".4f",
          "mean_shift_latest_minus_archive": "+.4f", "mean_shift_terminated": "+.4f",
          "mean_shift_completed": "+.4f"}), ""]
    return "\n".join(lines).rstrip() + "\n"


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

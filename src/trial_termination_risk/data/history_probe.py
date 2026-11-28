"""Exploratory probe of programmatic access to ClinicalTrials.gov record history.

Purpose: measure whether full version history can be fetched for the cohort, and at
what cost (versions per trial, seconds per trial, failures), before deciding whether
history-based features cover the whole cohort or a fixed sample. This is not the
production client.

Route probed: the endpoints the R package `cthist` used, which back the "history" tab
on clinicaltrials.gov. API v2 (the documented public API) has no history endpoint.
    list of versions:  GET https://clinicaltrials.gov/api/int/studies/{nct}?history=true
    one version:       GET https://clinicaltrials.gov/api/int/studies/{nct}/history/{n}

Rules the probe follows:
- An honest, fixed User-Agent and a fixed delay between every request.
- No retries. A 403 or 429 is a refusal and is recorded as such, not worked around.
- After `max_consecutive_refusals` refusals in a row the run stops.
- Every request is logged (status, headers, elapsed time) to a JSONL file under
  DATA_DIR/history/probe/, and successful responses are stored there as JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from trial_termination_risk.paths import history_dir

BASE = "https://clinicaltrials.gov/api/int/studies"
USER_AGENT = "trial-termination-risk-research/0.1 (public-registry research; low-rate probe)"
REFUSAL_CODES = {401, 403, 429}


@dataclass
class RequestLog:
    """One HTTP request and its outcome."""

    nct_id: str
    kind: str  # "versions" or "version"
    url: str
    status: int | None
    elapsed_s: float
    headers: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    requested_at: str = ""


def draw_sample(cohort: pd.DataFrame, n: int = 200, seed: int = 20261125) -> list[str]:
    """Fixed-seed sample spread across registration years.

    Takes roughly n / (number of years) trials from each year so early and late years
    are both represented, then trims to n. Sorting before shuffling keeps the draw
    reproducible regardless of the input row order.
    """
    rng = random.Random(seed)
    years = pd.to_datetime(cohort["study_first_submitted_date"]).dt.year
    groups = sorted(cohort.assign(_year=years).groupby("_year")["nct_id"])
    per_year = -(-n // len(groups))  # ceiling division
    picked: list[str] = []
    for _, ids in groups:
        ids = sorted(ids)
        rng.shuffle(ids)
        picked.extend(ids[:per_year])
    rng.shuffle(picked)
    return sorted(picked[:n])


def _get(session: requests.Session, url: str, nct_id: str, kind: str) -> tuple[RequestLog, dict | None]:
    started = time.monotonic()
    log = RequestLog(nct_id, kind, url, None, 0.0, requested_at=datetime.now(timezone.utc).isoformat())
    try:
        resp = session.get(url, timeout=30)
        log.status = resp.status_code
        log.headers = dict(resp.headers)
        body = resp.json() if resp.ok else None
    except (requests.RequestException, ValueError) as exc:
        log.error = f"{type(exc).__name__}: {exc}"
        body = None
    log.elapsed_s = round(time.monotonic() - started, 3)
    return log, body


def probe(
    nct_ids: list[str],
    out_dir: Path,
    delay_s: float = 2.0,
    max_consecutive_refusals: int = 3,
    fetch_versions: bool = True,
) -> list[RequestLog]:
    """Fetch the version list (and, if allowed, every version) for each trial."""
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    logs: list[RequestLog] = []
    refusals = 0
    log_path = out_dir / "requests.jsonl"

    def record(entry: RequestLog) -> None:
        logs.append(entry)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(entry)) + "\n")

    for nct_id in nct_ids:
        if refusals >= max_consecutive_refusals:
            print(f"stopping: {refusals} consecutive refusals")
            break
        entry, body = _get(session, f"{BASE}/{nct_id}?history=true", nct_id, "versions")
        record(entry)
        time.sleep(delay_s)
        if entry.status in REFUSAL_CODES:
            refusals += 1
            continue
        refusals = 0
        if body is None:
            continue
        trial_dir = out_dir / nct_id
        trial_dir.mkdir(exist_ok=True)
        (trial_dir / "versions.json").write_text(json.dumps(body), encoding="utf-8")
        changes = body.get("history", {}).get("changes", []) if fetch_versions else []
        for change in changes:
            n = change.get("version")
            v_entry, v_body = _get(session, f"{BASE}/{nct_id}/history/{n}", nct_id, "version")
            record(v_entry)
            time.sleep(delay_s)
            if v_entry.status in REFUSAL_CODES:
                refusals += 1
                break
            if v_body is not None:
                (trial_dir / f"v{n}.json").write_text(json.dumps(v_body), encoding="utf-8")
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=Path, required=True, help="text file, one NCT id per line")
    parser.add_argument(
        "--draw-from",
        type=Path,
        help="cohort CSV (nct_id, study_first_submitted_date); if given, draw the fixed-seed "
        "sample from it and write it to --sample before probing",
    )
    parser.add_argument("--n", type=int, default=200, help="sample size when drawing")
    parser.add_argument("--max-trials", type=int, default=3)
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()
    if args.draw_from is not None:
        # Written once and reused, so every probe run on the "sample" sees the same trials.
        ids = draw_sample(pd.read_csv(args.draw_from), n=args.n)
        args.sample.parent.mkdir(parents=True, exist_ok=True)
        args.sample.write_text("\n".join(ids) + "\n", encoding="utf-8")
    ids = [line.strip() for line in args.sample.read_text().splitlines() if line.strip()]
    run_dir = history_dir() / "probe" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    logs = probe(ids[: args.max_trials], run_dir, delay_s=args.delay)
    for entry in logs:
        print(entry.nct_id, entry.kind, entry.status, entry.elapsed_s, entry.error or "")
    print(f"log: {run_dir / 'requests.jsonl'}")


if __name__ == "__main__":
    main()

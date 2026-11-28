"""One-request check of whether AACT archive downloads can be scripted.

Usage:
    uv run python -m trial_termination_risk.archives.download_probe [--date YYYY-MM-DD]

Sends exactly one GET to one archive's download URL from `configs/archives.yaml` and
reports what came back, without downloading the archive:
- an honest, fixed User-Agent; no cookies, session, token or credentials;
- redirects are not followed, so a redirect (to a sign-in page or to file storage) is
  reported as such rather than turned into a second request;
- the response is streamed and closed after the headers, so no archive body is read.

The answer decides whether the remaining archives can be fetched by script (which would
still need an approved rate) or stay a manual download behind the AACT account.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import requests

from trial_termination_risk.archives.catalog import load_catalog

USER_AGENT = "trial-termination-risk-research/0.1 (public-registry research; single download check)"


def probe(url: str, timeout: float = 30.0) -> dict:
    """One GET to `url`; return status, selected headers and a verdict. Reads no body."""
    sent_at = datetime.now(UTC).isoformat(timespec="seconds")
    with requests.get(
        url,
        headers={"User-Agent": USER_AGENT},
        allow_redirects=False,
        stream=True,
        timeout=timeout,
    ) as resp:
        headers = {k: v for k, v in resp.headers.items()
                   if k.lower() in {"content-type", "content-length", "content-disposition", "location"}}
        status = resp.status_code
    ctype = headers.get("Content-Type", headers.get("content-type", ""))
    location = headers.get("Location", headers.get("location", ""))
    if status == 200 and ("zip" in ctype or "octet-stream" in ctype):
        verdict = "download started: scripted downloads work without sign-in"
    elif status in (301, 302, 303, 307, 308):
        verdict = f"redirect to {location or '(no location)'}; not followed"
    elif status in (401, 403):
        verdict = "refused: downloads stay manual"
    elif status == 200:
        verdict = f"200 with content type {ctype!r}: not an archive (likely a sign-in or HTML page)"
    else:
        verdict = f"unexpected status {status}"
    return {"sent_at_utc": sent_at, "url": url, "status": status, "headers": headers, "verdict": verdict}


def main() -> None:
    parser = argparse.ArgumentParser(description="One-request check of AACT archive downloads.")
    parser.add_argument("--date", default="2017-03-09", help="archive date from the catalog")
    args = parser.parse_args()
    archive = next(a for a in load_catalog() if a.date == args.date)
    print(json.dumps(probe(archive.url), indent=2))


if __name__ == "__main__":
    main()

"""The approved stable-field set (configs/features_stable_v1.yaml) against the drift field list."""

import yaml

from trial_termination_risk.archives import drift
from trial_termination_risk.paths import CONFIG_DIR, DOCS_DIR


def _config() -> dict:
    return yaml.safe_load((CONFIG_DIR / "features_stable_v1.yaml").read_text(encoding="utf-8"))


def test_stable_set_is_approved_and_names_drift_fields():
    cfg = _config()
    assert cfg["status"] == "approved" and cfg["threshold"] == 0.05
    assert cfg["source"] == "docs/drift_2019.md"
    assert len(cfg["fields"]) == len(set(cfg["fields"])) == 15
    assert set(cfg["fields"]) <= set(drift.FIELD_NAMES)
    assert cfg["sensitivity_additions"] == ["collaborator_classes_coarse"]
    assert not set(cfg["sensitivity_additions"]) & set(cfg["fields"])


def drift_shares() -> dict[str, float]:
    """changed_share per field from the "Change by field" table of the committed drift report."""
    text = (DOCS_DIR / "drift_2019.md").read_text(encoding="utf-8")
    section = text.split("## Change by field", 1)[1].split("\n## ", 1)[0]
    rows = [line.strip("|").split("|") for line in section.splitlines() if line.startswith("| ")]
    header = [c.strip() for c in rows[0]]
    col = header.index("changed_share")
    return {r[0].strip(): float(r[col]) for r in rows[1:]}


def test_stable_set_follows_the_threshold_rule_in_the_report():
    """The listed fields are exactly the drift report's fields under the threshold.

    Criteria hashes are excluded: free text is never a stable categorical field, and
    its content-level share (50%) is far above any threshold anyway.
    """
    cfg = _config()
    shares = {f: v for f, v in drift_shares().items() if not f.startswith("criteria_text")}
    assert set(shares) == {f for f in drift.FIELD_NAMES if not f.startswith("criteria_text")}
    assert {f for f, v in shares.items() if v < cfg["threshold"]} == set(cfg["fields"])
    below_ten = {f for f, v in shares.items() if v < 0.10}
    assert below_ten - set(cfg["fields"]) == set(cfg["sensitivity_additions"])


def test_outcome_counts_are_measured_and_not_stable():
    """Outcome counts (archive view v3) are in the drift report and above the threshold, so the set is unchanged."""
    cfg = _config()
    shares = drift_shares()
    for field in ("primary_outcome_count", "secondary_outcome_count"):
        assert field in shares and shares[field] >= cfg["threshold"]
        assert field not in cfg["fields"] and field not in cfg["sensitivity_additions"]

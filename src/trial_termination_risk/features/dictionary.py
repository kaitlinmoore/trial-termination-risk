"""The feature dictionary: what each RQ1 feature is, where it comes from, and which sets use it.

Usage:
    uv run python -m trial_termination_risk.features.dictionary   # writes docs/features.md

`configs/features_v2.yaml` is the single description of the features (v1 is kept as the
record of the v1 tables and still loads with `load_dictionary(V1_PATH)`). Everything that
needs to know about a feature reads it through this module: the group functions put
out exactly the columns it lists, the feature contract (`schema.py`) checks columns,
dtypes and allowed values against it, the models pick their columns with
`feature_columns(set_name)`, and `docs/features.md` is generated from it. Keeping one
source means a feature can't be added in code without being documented and placed in
the feature sets.

A `multi_hot` feature expands to one boolean column per value (`<name>__<value>` in
lower case); every other feature is one column. `stable_field` links a feature to the
drift field it was measured as (`archives/drift.py`), which is how membership of the
honest sets is checked against `configs/features_stable_v1.yaml` and the dictionary's
`feature_set_rules` (`membership_problems`). A feature may be in no set at all: its
columns stay in the tables, but no model reads them (v2: the FDA-regulated flags).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from trial_termination_risk.paths import CONFIG_DIR, DOCS_DIR

DICTIONARY_PATH = CONFIG_DIR / "features_v2.yaml"
V1_PATH = CONFIG_DIR / "features_v1.yaml"
TYPES = ("category", "multi_hot", "integer", "float", "boolean")
SOURCES = ("view", "latest_always", "point_in_time")
MISSING_RULES = ("category", "zero", "null", "indicator", "prior_mean")
# Every set a dictionary version may define; each dictionary lists its own in `feature_sets`.
FEATURE_SETS = ("full", "honest", "honest_plus_collaborators", "honest_plus_ta")
GROUPS = ("design", "eligibility", "scale", "timing", "outcomes", "oversight", "sponsors", "therapeutic_area",
          "sponsor_history")
MISSING_LEVEL = "MISSING"


@dataclass(frozen=True)
class Feature:
    """One dictionary entry. `values` for category and multi_hot; `range` (low, high, None = open) for numbers."""

    name: str
    group: str
    type: str
    source: str
    sets: tuple[str, ...]
    missing: str
    doc: str
    stable_field: str | None = None
    values: tuple[str, ...] = ()
    range: tuple[float | None, float | None] = (None, None)
    indicator: str | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        """The table columns this feature fills."""
        if self.type == "multi_hot":
            return tuple(multi_hot_column(self.name, v) for v in self.values)
        return (self.name,)


def multi_hot_column(name: str, value: str) -> str:
    """Column name for one value of a multi-hot feature: `intervention_type__dietary_supplement`."""
    return f"{name}__{re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')}"


@dataclass(frozen=True)
class Dictionary:
    """The parsed dictionary: its version, the feature entries in order, and the raw config."""

    version: str
    features: tuple[Feature, ...]
    raw: dict

    def feature(self, name: str) -> Feature:
        for f in self.features:
            if f.name == name:
                return f
        raise KeyError(name)

    @property
    def columns(self) -> tuple[str, ...]:
        """Every feature column, in dictionary order."""
        return tuple(c for f in self.features for c in f.columns)

    def by_group(self, group: str) -> tuple[Feature, ...]:
        return tuple(f for f in self.features if f.group == group)

    @property
    def set_names(self) -> tuple[str, ...]:
        """The feature sets this dictionary defines, in its order."""
        return tuple(self.raw.get("feature_sets", {}))

    def feature_columns(self, set_name: str) -> list[str]:
        """The columns of one feature set (v2: `full`, `honest`, `honest_plus_collaborators`, `honest_plus_ta`)."""
        if set_name not in self.set_names:
            raise KeyError(f"unknown feature set {set_name!r}; expected one of {self.set_names}")
        return [c for f in self.features if set_name in f.sets for c in f.columns]

    def unused_features(self) -> tuple[Feature, ...]:
        """Features in no set: built into the tables, read by no model."""
        return tuple(f for f in self.features if not f.sets)

    def column_feature(self) -> dict[str, Feature]:
        """Map each column to the feature entry that fills it."""
        return {c: f for f in self.features for c in f.columns}


def _parse_feature(raw: dict) -> Feature:
    rng = raw.get("range") or [None, None]
    return Feature(
        name=raw["name"],
        group=raw["group"],
        type=raw["type"],
        source=raw["source"],
        sets=tuple(raw["sets"]),
        missing=str(raw["missing"]),
        doc=raw["doc"],
        stable_field=raw.get("stable_field"),
        values=tuple(str(v) for v in raw.get("values", ())),
        range=(rng[0], rng[1]),
        indicator=raw.get("indicator"),
    )


def check_dictionary(d: Dictionary) -> list[str]:
    """Ways the dictionary is malformed (empty list if none). Independent of any data."""
    problems = []
    names = [f.name for f in d.features]
    if len(names) != len(set(names)):
        problems.append("feature names are not unique")
    cols = d.columns
    if len(cols) != len(set(cols)):
        problems.append("feature columns are not unique")
    if not set(d.set_names) <= set(FEATURE_SETS) or "full" not in d.set_names:
        problems.append(f"feature_sets must include full and only sets from {FEATURE_SETS}")
    for f in d.features:
        where = f"feature {f.name}"
        if f.type not in TYPES:
            problems.append(f"{where}: unknown type {f.type}")
        if f.source not in SOURCES:
            problems.append(f"{where}: unknown source {f.source}")
        if f.missing not in MISSING_RULES:
            problems.append(f"{where}: unknown missing rule {f.missing}")
        if f.group not in GROUPS:
            problems.append(f"{where}: unknown group {f.group}")
        if not set(f.sets) <= set(d.set_names):
            problems.append(f"{where}: sets must be among the dictionary's feature_sets")
        if f.sets and "full" not in f.sets:
            problems.append(f"{where}: a feature in any set must be in full")
        if f.type in ("category", "multi_hot") and not f.values:
            problems.append(f"{where}: {f.type} needs values")
        if f.type == "category" and f.missing == "category" and MISSING_LEVEL not in f.values:
            problems.append(f"{where}: missing rule category needs a {MISSING_LEVEL} value")
        if f.missing == "indicator":
            if not f.indicator or f.indicator not in names:
                problems.append(f"{where}: indicator rule needs an indicator feature that exists")
            elif d.feature(f.indicator).type != "boolean":
                problems.append(f"{where}: indicator {f.indicator} is not boolean")
    return problems


def load_dictionary(path: Path | None = None) -> Dictionary:
    """Read and check the feature dictionary (default: configs/features_v2.yaml)."""
    raw = yaml.safe_load((path or DICTIONARY_PATH).read_text(encoding="utf-8"))
    d = Dictionary(version=raw["version"], features=tuple(_parse_feature(f) for f in raw["features"]), raw=raw)
    problems = check_dictionary(d)
    if problems:
        raise ValueError("feature dictionary is malformed:\n- " + "\n- ".join(problems))
    return d


def load_stable_set(path: Path | None = None) -> tuple[frozenset[str], frozenset[str]]:
    """The approved stable fields and the sensitivity additions (features_stable_v1.yaml)."""
    raw = yaml.safe_load((path or CONFIG_DIR / "features_stable_v1.yaml").read_text(encoding="utf-8"))
    return frozenset(raw["fields"]), frozenset(raw.get("sensitivity_additions", ()))


def expected_sets(d: Dictionary, f: Feature, stable: frozenset[str], additions: frozenset[str]) -> set[str]:
    """The sets a feature belongs in under the stable-set config and the dictionary's `feature_set_rules`.

    - Features named in `excluded_from_all_sets` are in no set (v2: the FDA-regulated flags).
    - Every other feature is in `full`.
    - `honest`: the stable_field is a stable field, or the group is in `honest_extra_groups`
      (v2: sponsor history, identical across views by construction).
    - `honest_plus_collaborators`: honest, or the stable_field is a sensitivity addition.
    - `honest_plus_ta`: honest, or the group is in `honest_plus_ta_extra_groups` (therapeutic area).
    Only sets the dictionary defines are returned (v1 has no rules and no `honest_plus_ta`).
    """
    rules = d.raw.get("feature_set_rules", {})
    if f.name in set(rules.get("excluded_from_all_sets", ())):
        return set()
    honest = f.stable_field in stable or f.group in set(rules.get("honest_extra_groups", ()))
    want = {"full"}
    if honest:
        want.add("honest")
    if honest or f.stable_field in additions:
        want.add("honest_plus_collaborators")
    if honest or f.group in set(rules.get("honest_plus_ta_extra_groups", ())):
        want.add("honest_plus_ta")
    return want & set(d.set_names)


def membership_problems(d: Dictionary, stable: frozenset[str], additions: frozenset[str]) -> list[str]:
    """Where a feature's written `sets` disagree with the sets the rules give it (`expected_sets`).

    Proposals to widen the honest set go through these rules: the stable-set config (or
    the dictionary's `feature_set_rules`) changes first, and the `sets` lists follow.
    """
    problems = []
    for f in d.features:
        want = expected_sets(d, f, stable, additions)
        for name in d.set_names:
            if (name in f.sets) != (name in want):
                problems.append(f"{f.name}: {name} membership disagrees with the set rules")
    return problems


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|")


def render(d: Dictionary) -> str:
    """docs/features.md: the dictionary as tables, one per group, plus the set summary."""
    raw = d.raw
    lines = [
        "# Features (generated)\n",
        (f"Generated by `trial_termination_risk.features.dictionary` from `configs/{d.version}.yaml` "
         f"({d.version}, {raw.get('status', 'unknown')}); do not edit by hand. Methodology: "
         "`docs/methodology.md` (Features).\n"),
        "## Sources\n",
        *[f"- `{k}`: {v}" for k, v in raw["sources"].items()],
        "",
        "## Missing-value rules\n",
        *[f"- `{k}`: {v}" for k, v in raw["missing_rules"].items()],
        "",
        "## Feature sets\n",
        *[f"- `{k}`: {v} ({len(d.feature_columns(k))} columns)" for k, v in raw["feature_sets"].items()],
        *([("- In no set (kept in the tables, read by no model): "
            + ", ".join(f"`{f.name}`" for f in d.unused_features()))] if d.unused_features() else []),
        "",
    ]
    for group in GROUPS:
        feats = d.by_group(group)
        if not feats:
            continue
        lines += [f"## {group.replace('_', ' ').capitalize()}\n",
                  "| feature | type | columns | values or range | source | stable field | sets | missing | description |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for f in feats:
            if f.values:
                vals = ", ".join(f.values)
            elif f.type in ("integer", "float"):
                lo, hi = f.range
                vals = f"[{'' if lo is None else lo}, {'' if hi is None else hi}]"
            else:
                vals = "true, false"
            cols = f"{len(f.columns)} (`{f.name}__*`)" if f.type == "multi_hot" else "1"
            missing = f"{f.missing} (`{f.indicator}`)" if f.indicator else f.missing
            lines.append(
                f"| `{f.name}` | {f.type} | {cols} | {_cell(vals)} | {f.source} | {f.stable_field or '-'} | "
                f"{', '.join(f.sets) or 'none'} | {missing} | {_cell(f.doc)} |"
            )
        lines.append("")
    ta = raw["therapeutic_area"]
    lines += ["## Therapeutic area categories\n",
              f"Level: {ta['level']}." + (f" Status: {ta['status']}." if "status" in ta else "") + "\n",
              "| column | MeSH heading |", "|---|---|"]
    lines += [f"| `ta__{k}` | {v} |" for k, v in ta["categories"].items()]
    lines += [f"| `ta__other` | {', '.join(ta['pooled_as_other'])}; or browse terms with none of the headings |", ""]
    sh = raw["sponsor_history"]
    lines += ["## Sponsor history\n"] + [f"- {k.replace('_', ' ')}: {v}" for k, v in sh.items() if k != "smoothing"]
    sm = sh["smoothing"]
    lines += [(f"- smoothing: {sm['rule']}, {sm['pseudo_trials']} pseudo-trials; {sm['formula']}; pooled rate: "
              f"{sm['pooled_rate']}"), ""]
    return "\n".join(lines)


def main() -> None:
    d = load_dictionary()
    dest = DOCS_DIR / "features.md"
    dest.write_text(render(d), encoding="utf-8", newline="\n")
    print(f"Wrote {dest} ({len(d.features)} features, {len(d.columns)} columns)")


if __name__ == "__main__":
    main()

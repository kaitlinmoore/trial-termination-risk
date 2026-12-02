"""Sponsor normalization, the alias file, and point-in-time history at its boundaries."""

import pandas as pd
import pytest

from trial_termination_risk.features import sponsor_history as sh


@pytest.mark.parametrize(("raw", "want"), [
    ("Pfizer", "pfizer"),
    ("Pfizer Inc.", "pfizer"),
    ("Novo Nordisk A/S", "novo nordisk"),
    ("Eli Lilly and Company", "eli lilly"),
    ("Merck Sharp & Dohme LLC", "merck sharp and dohme"),
    ("Hoffmann-La Roche", "hoffmann la roche"),
    ("The Medicines Company", "medicines"),
    ("UCB BIOPHARMA S.P.R.L.", "ucb biopharma"),
    ("Dompé Farmaceutici S.p.A", "dompe farmaceutici"),
    # Clauses written onto old records after an acquisition: back to the registering company.
    ("Wyeth is now a wholly owned subsidiary of Pfizer", "wyeth"),
    ("Genzyme, a Sanofi Company", "genzyme"),
    ("AbbVie (prior sponsor, Abbott)", "abbott"),
    ("Baxalta now part of Shire", "baxalta"),
    ("Pfizer's Upjohn has merged with Mylan to form Viatris Inc.", "pfizer s upjohn"),
    ("Cubist Pharmaceuticals LLC, a subsidiary of Merck & Co., Inc. (Rahway, New Jersey USA)",
     "cubist pharmaceuticals"),
    ("Naurex, Inc, an affiliate of Allergan plc", "naurex"),
    # Words that only look like clause starters stay.
    ("Unit Therapeutics", "unit therapeutics"),
    (None, None),
    ("  ", None),
])
def test_normalize_name(raw, want):
    assert sh.normalize_name(raw) == want


def test_project_alias_file_loads_and_is_well_formed():
    a = sh.load_aliases()
    assert len(a.mapping) > 50
    assert a.key("Janssen Research & Development, LLC") == a.key("Johnson & Johnson Pharmaceutical Research & "
                                                                 "Development, L.L.C.") == "janssen"
    assert a.key("Wyeth is now a wholly owned subsidiary of Pfizer") == "wyeth"  # not merged into Pfizer
    assert a.key("Some Unlisted Biotech, Inc.") == "some unlisted biotech"


def _write_aliases(tmp_path, rows):
    p = tmp_path / "aliases.csv"
    p.write_text("normalized_name,sponsor_key,relation,note\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def test_alias_file_rejects_unnormalized_names_and_chains(tmp_path):
    with pytest.raises(ValueError, match="normalized form"):
        sh.load_aliases(_write_aliases(tmp_path, ["Acme Inc.,acme,variant,"]))
    with pytest.raises(ValueError, match="mapped elsewhere"):
        sh.load_aliases(_write_aliases(tmp_path, ["acme labs,acme,variant,", "acme,acme group,variant,"]))
    with pytest.raises(ValueError, match="relation"):
        sh.load_aliases(_write_aliases(tmp_path, ["acme labs,acme,cousin,"]))


TARGET_DATE = "2012-01-01"


def pop_row(nct, sponsor, reg, status, completion=None, primary=None):
    return {"nct_id": nct, "lead_sponsor_name": sponsor, "study_first_submitted_date": pd.Timestamp(reg),
            "overall_status": status, "completion_date": pd.Timestamp(completion) if completion else pd.NaT,
            "primary_completion_date": pd.Timestamp(primary) if primary else pd.NaT}


@pytest.fixture
def population():
    a, b = "Sponsor A Inc.", "Sponsor B"
    return pd.DataFrame([
        pop_row("P1", a, "2010-01-01", "Completed", "2011-01-01"),             # counts: resolved, completed
        pop_row("P2", a, "2010-06-01", "Terminated", "2012-06-01"),            # registered; resolved after T
        pop_row("P3", "SPONSOR A, LLC", TARGET_DATE, "Completed", "2012-03-01"),  # same day as T: not prior
        pop_row("P4", a, "2013-01-01", "Terminated", "2013-06-01"),            # registered later
        pop_row("P5", a, "2011-06-01", "Terminated", "2011-12-31"),            # resolved the day before
        pop_row("P6", a, "2011-12-31", "Completed", "2011-01-01"),             # registered after it resolved
        pop_row("P7", a, "2011-03-01", "Completed", None, "2011-09-01"),       # primary completion only
        pop_row("P8", a, "2011-01-01", "Completed", TARGET_DATE),              # resolved on T's date
        pop_row("P9", a, "2010-01-01", "Withdrawn", "2010-05-01"),             # never resolved
        pop_row("P10", a, "2011-01-01", "Recruiting"),                         # still running
        pop_row("T", a, TARGET_DATE, "Terminated", "2013-01-01"),              # the target itself
        pop_row("B1", b, "2009-01-01", "Terminated", "2010-01-01"),
        pop_row("B2", b, "2009-01-01", "Completed", "2010-01-01"),
    ])


def test_prior_history_boundaries(population):
    targets = population.loc[population["nct_id"] == "T", ["nct_id", "study_first_submitted_date",
                                                          "lead_sponsor_name"]]
    out = sh.prior_history(targets, population, sh.Aliases({}), pseudo_trials=10).loc["T"]
    # Registered strictly before 2012-01-01: P1, P2, P5, P6, P7, P8, P9, P10 (not P3, P4 or T itself).
    assert out["sponsor_prior_registered"] == 8
    # Resolved strictly before: P1, P5, P6, P7 (not P2 or P8, which resolve on or after T's date).
    assert out["sponsor_prior_resolved"] == 4
    # Pooled before T: those four plus B1 and B2 -> 6 resolved, 2 terminated (P5, B1).
    assert out["pooled_rate"] == pytest.approx(2 / 6)
    assert out["sponsor_prior_termination_rate"] == pytest.approx((1 + 10 * 2 / 6) / (4 + 10))
    assert out["sponsor_key"] == "sponsor a"


def test_later_registered_and_later_resolved_trials_never_count(population):
    targets = population.loc[population["nct_id"] == "T", ["nct_id", "study_first_submitted_date",
                                                          "lead_sponsor_name"]]
    base = sh.prior_history(targets, population, sh.Aliases({}), 10).loc["T"]
    # Make every later-registered or later-resolved trial terminated: nothing may move.
    later = population.copy()
    later.loc[later["nct_id"].isin(["P2", "P3", "P4", "P8"]), "overall_status"] = "Terminated"
    moved = sh.prior_history(targets, later, sh.Aliases({}), 10).loc["T"]
    assert moved.equals(base)


def test_a_sponsor_with_no_history_gets_the_pooled_rate(population):
    targets = pd.DataFrame([{"nct_id": "N", "study_first_submitted_date": pd.Timestamp(TARGET_DATE),
                             "lead_sponsor_name": "Brand New Bio"}])
    out = sh.prior_history(targets, population, sh.Aliases({}), 10).loc["N"]
    assert out["sponsor_prior_registered"] == 0 and out["sponsor_prior_resolved"] == 0
    assert out["sponsor_prior_termination_rate"] == pytest.approx(out["pooled_rate"])


def test_aliases_merge_histories(population):
    targets = pd.DataFrame([{"nct_id": "N", "study_first_submitted_date": pd.Timestamp("2014-01-01"),
                             "lead_sponsor_name": "Sponsor B"}])
    alone = sh.prior_history(targets, population, sh.Aliases({}), 10).loc["N"]
    merged = sh.prior_history(targets, population, sh.Aliases({"sponsor a": "sponsor b"}), 10).loc["N"]
    assert alone["sponsor_prior_registered"] == 2
    assert merged["sponsor_prior_registered"] == 2 + 11  # all of A's trials registered before 2014, incl. P3 and T


# The 90-day resolution buffer (feature v2): a prior trial counts as resolved only when it
# resolved at least 90 days before the target's registration.
BUFFER_TARGET = pd.Timestamp("2015-06-30")


def _buffer_case(days_before: int, status: str = "Terminated") -> pd.DataFrame:
    """A target and one prior trial of the same sponsor that resolved `days_before` days before it."""
    resolved = BUFFER_TARGET - pd.Timedelta(days=days_before)
    return pd.DataFrame([
        pop_row("PRIOR", "Sponsor C", "2010-01-01", status, resolved.strftime("%Y-%m-%d")),
        pop_row("OTHER", "Sponsor D", "2009-01-01", "Completed", "2010-01-01"),  # keeps a pooled rate
        pop_row("T", "Sponsor C", BUFFER_TARGET.strftime("%Y-%m-%d"), "Recruiting"),
    ])


def _target_history(pop: pd.DataFrame, buffer_days: int) -> pd.Series:
    targets = pop.loc[pop["nct_id"] == "T", ["nct_id", "study_first_submitted_date", "lead_sponsor_name"]]
    return sh.prior_history(targets, pop, sh.Aliases({}), 10, buffer_days).loc["T"]


@pytest.mark.parametrize(("days_before", "counts"), [(89, False), (90, True), (91, True)])
def test_resolution_buffer_boundary(days_before, counts):
    out = _target_history(_buffer_case(days_before), buffer_days=90)
    assert out["sponsor_prior_registered"] == 1  # registration has no buffer
    assert out["sponsor_prior_resolved"] == int(counts)
    # The pooled rate uses the same cutoff: with the prior trial counted, 1 of 2 resolved trials terminated.
    assert out["pooled_rate"] == pytest.approx(0.5 if counts else 0.0)
    want = (1 + 10 * 0.5) / (1 + 10) if counts else 0.0
    assert out["sponsor_prior_termination_rate"] == pytest.approx(want)


def test_buffer_of_one_day_is_the_v1_rule():
    # v1: resolved strictly before registration. One day before counts, the same day doesn't.
    assert _target_history(_buffer_case(1), buffer_days=1)["sponsor_prior_resolved"] == 1
    assert _target_history(_buffer_case(0), buffer_days=1)["sponsor_prior_resolved"] == 0


def test_buffer_applies_to_retrospective_registration():
    # A trial registered after it resolved counts from its registration: 30 days before T is too late.
    pop = _buffer_case(400)
    pop.loc[pop["nct_id"] == "PRIOR", "study_first_submitted_date"] = BUFFER_TARGET - pd.Timedelta(days=30)
    assert _target_history(pop, buffer_days=90)["sponsor_prior_resolved"] == 0


def test_buffer_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        _target_history(_buffer_case(100), buffer_days=0)

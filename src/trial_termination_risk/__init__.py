"""Termination-risk modelling for industry-sponsored Phase 2/3 trials on public ClinicalTrials.gov data.

Subpackages:
- data: cohort selection, temporal split assignment, data loading and record-history access.
- features: as-registered and latest-record feature builders.
- models: baselines and gradient-boosted models.
- nlp: LLM extraction of eligibility-criteria features.
- reasons: taxonomy and classifier for termination reasons (analysis output only, never features).
- audit: aggregate data-quality and coverage checks on the pinned snapshot.
"""

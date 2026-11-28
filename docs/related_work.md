# Related work

Status: exploratory literature review, November 2026. It records what published work covers, the figures later results will be compared against, and which candidate extensions remain open. It makes no result claims.

Conventions: "as-registered" means a feature value taken from the first registry version (or the version current at registration); "latest record" means the value in a current snapshot such as AACT. "Not reported" means the source doesn't say. Where only an abstract or summary page could be read, the entry says so. Preprints and workshop abstracts are marked as not peer reviewed.

## 1. Summary

Predicting termination from ClinicalTrials.gov is well established. Five areas were candidates for extension. Their status in the literature found:

| # | Candidate contribution | Verdict | Why |
|---|---|---|---|
| 1 | As-registered features rebuilt from record history, and the leakage gap (same model, latest-record vs as-registered features) | **Partly covered** | Kaushik (2026, workshop abstract) measured a leakage gap on AACT: ROC-AUC rose from 0.70 to 0.85 when actual enrollment was allowed. That work controlled leakage by restricting to anticipated enrollment and redacting text, not by rebuilding features from version history. Kullman (2026, preprint) used full version histories of industry Phase 2–3 drug trials, but to test in-trial change signals at landmarks, not as-registered baselines. Yerunkar et al. (2026) used `cthist` to recover anticipated enrollment. No study found rebuilds the full feature set from the first registry version and compares the same model against latest-record features. |
| 2 | Temporal held-out evaluation | **Covered** | Temporal splits are already used: HINT/TOP (Fu et al. 2022, split by registration date, outcome target), Ma et al. (2025, five prospective start-year splits, accrual-related termination), TrialEnroll (Yue et al. 2024) and Kaushik (2026, chronological split, all-cause discontinuation). It belongs in the design as standard practice, not as a contribution. |
| 3 | Calibration and top-k capture for portfolio review | **Partly covered** | Ma et al. (2025) report Brier scores and recalibration (isotonic, Platt, spline) under temporal validation, but for accrual-related termination only, across all sponsors. Kaushik (2026) reports recall at a 20% review budget but no calibration. Iannantuono et al. (2026) report a calibration plot and Brier score with internal bootstrap validation only, for breast cancer trials. No study found reports reliability curves and top-k capture together for all-cause termination of industry Phase 2/3 trials under a temporal split. |
| 4 | LLM extraction of eligibility features, schema validity and field correctness checked separately, used as termination predictors | **Open as a combination** | Eligibility text has been used as counts (Elkin and Zhu 2021), Chia-derived search features (Kavalci and Hartshorn 2023) and ClinicalBERT embeddings (Kaushik 2026). Structured LLM extraction from eligibility text exists for patient matching and cohort queries (Wong et al. 2023; Lee et al. 2025, which reports high hallucination rates), and JSON-schema validation of LLM output has been used. No study found uses validated LLM-extracted eligibility features as termination predictors. |
| 5 | Validated taxonomy of "why stopped" reasons | **Covered** | Pak et al. (2015) hand-classified about 3,100 terminated trials. Razuvayevskaya et al. (2024) built a 17-class multi-label BERT classifier on about 3,750 curated reasons, with cross-validated micro-F1 0.91 and inter-annotator kappa 0.66–0.80, applied it to about 28,500 stopped trials, and released the data and model (Apache-2.0). Williams et al. (2015), Bowling et al. (2025, industry Phase 2/3, 2013–2023) and others give hand-coded breakdowns. What remains is narrower: the reason mix for this cohort, and comparing a new classifier with the released one (section 3). |

Two of the candidates that looked like gaps (2 and 5) are covered, and two (1 and 3) are partly covered. The clearest remaining extension is the combination in (1): rebuilding the whole feature set from the first registry version and measuring the gap against the latest record for the same model and split. Calibration plus top-k capture (3) and LLM-extracted eligibility features (4) are smaller extensions.

## 2. Prior-work table

Abbreviations: CV = cross-validation; RUS = random under-sampling; TP = this project.

| Citation | Task and target | Data and n | Features: as-registered or latest | Split | Calibration | Headline metric | Notes |
|---|---|---|---|---|---|---|---|
| Geletta, Follett and Laugerman 2019, BMC Med Inform Decis Mak ([doi](https://doi.org/10.1186/s12911-019-0973-y)) | Terminated (1) vs completed (0) | ClinicalTrials.gov via CTTI, data through 29 Sep 2017; 119,591 trials that started before May 2015 | 25 LDA topics from the brief summary plus six structured fields (purpose, intervention type, phase, model, allocation, enrollment group). Timing not reported; enrollment group not stated as actual or anticipated | Random 70/30 | Not reported | No AUC reported; ROC curve only (sensitivity about 0.6 at false-positive rate about 0.3) | |
| Elkin and Zhu 2021, Sci Rep 11:3446 ([doi](https://doi.org/10.1038/s41598-021-82840-x), [PMC7876037](https://pmc.ncbi.nlm.nih.gov/articles/PMC7876037/)) | Terminated vs completed | ClinicalTrials.gov XML, May 2019; 311,260 trials filtered to 68,999 (61,095 completed, 7,094 terminated; the counts don't sum) | 640 features: administrative, design (including countries and site counts), eligibility statistics, keyword TF-IDF, Doc2Vec of the description. Timing not reported; all from one snapshot | Five-fold CV with a 20% hold-out; not temporal | Not reported | Ensemble XGBoost with RUS: AUC 0.730, balanced accuracy 67.2%, F1 31.2% | Site and country counts from a latest snapshot are a leakage risk; the paper does not discuss it. |
| Kavalci and Hartshorn 2023, Sci Rep 13:121 ([doi](https://doi.org/10.1038/s41598-023-27416-7)) | Completed ("success") vs terminated or withdrawn ("failure") | AACT snapshot 6 Jul 2022; 420,268 records in AACT, 112,647 after removing pre-2011 registrations; final modeling n not given in the text (in tables) | 24 study-characteristic fields, 12,864 eligibility search features built from the Chia corpus, disease categories. Timing not reported | 70/30 train/test (random or temporal not stated; no temporal split described); five-fold CV for model comparison | Not reported | XGBoost, all phases: ROC-AUC 0.80, balanced accuracy 0.70 | The 420,268 figure is the AACT total, not the modeling set. The failure class includes withdrawn trials, so the target differs from TP's. |
| Qi, Yang, Zou and Hu 2024, Quant Biol 12(2):205–214 ([doi](https://doi.org/10.1002/qub2.43), [PMC12806306](https://pmc.ncbi.nlm.nih.gov/articles/PMC12806306/)) | Survival; event = completion, other statuses censored | ClinicalTrials.gov, trials in pregnant women starting 2009–2018; n = 819 | 33 covariates (planned sample size, countries, sponsor, design). Timing not reported | Random 80/20 | Brier score over time (figure only); no integrated Brier or calibration plot | C-index 0.75 test (DAE-DSR) vs 0.70 DeepSurv, 0.71 Cox | PMC ID and 2024 year confirmed. The population is narrow (pregnancy trials, n = 819), so it is weak support for a general claim. |
| Wang, Theodorou, Fu, Xiao and Sun 2023, PyTrial, arXiv ([2306.04018](https://arxiv.org/abs/2306.04018)) | Software and benchmark: six tasks including site selection and trial outcome prediction | 23 datasets | n/a | Not stated on the abstract page | n/a | n/a | The abstract lists no termination task. |
| Fu, Huang, Xiao, Glass and Sun 2022, HINT, Patterns 3(4):100445 ([doi](https://doi.org/10.1016/j.patter.2022.100445), [arXiv 2102.04252](https://arxiv.org/abs/2102.04252)) | Trial outcome (primary-endpoint success, p < 0.05) and approval; not termination | TOP benchmark (about 11.6k trials per a later audit) | Drug molecules, disease codes, eligibility text | **Temporal by registration date** (cut dates in 2014 by phase); 15% of training used for validation | Not reported | PR-AUC 0.77 / 0.61 / 0.62 for Phases I / II / III | Different target from TP. Its temporal split is relevant to contribution 2. |
| Jin, Chen, Ding, Wang and Yu 2024/2025, arXiv ([2411.17595](https://arxiv.org/abs/2411.17595), v2 Mar 2025) | Trial outcome prediction with GPT-4o, GPT-3.5, GPT-4mini and Llama3, compared against HINT | Not named on the abstract page | n/a | Not stated on the abstract page | Not stated | LLMs struggled to identify negative outcomes; HINT was better on negative samples | Abstract only. The task is framed as outcome prediction, not termination. |
| **New:** Kaushik 2026, NeurIPS 2026 WiML poster ([abstract](https://neurips.cc/virtual/2026/163735)), not peer reviewed | Discontinuation vs completion (exact status definition not given) | AACT; 154,421 interventional trials with a terminal status, 18.5% discontinued | Current record, with leakage controls: anticipated enrollment only, post-hoc vocabulary redacted from text, "why stopped" excluded. No version history | Random and chronological | Not reported | Leakage-controlled temporal: ROC-AUC 0.736, PR-AUC 0.468; 38.6% of discontinued trials in the top 20%. Allowing actual enrollment: ROC-AUC 0.851 vs 0.703 (random split) | Closest prior work on the leakage gap. The abstract doesn't say how anticipated enrollment was obtained for closed trials, whose current records usually hold actual enrollment. |
| **New:** Kullman 2026, Research Square preprint ([doi](https://doi.org/10.21203/rs.3.rs-11447828/v1)), not peer reviewed | Terminated vs completed; secondary outcome termination for enrollment reasons | Industry Phase 2, 2/3 and 3 drug trials starting 2014–2021; random sample of 3,985 from 13,605 | **Version history** (up to 60 versions per trial), signals from versions before 12-, 24- and 36-month landmarks: enrollment cut of 20% or more, primary-outcome change, completion-date postponement. No as-registered baseline covariates | None (landmark design, risk ratios) | Not reported | 24-month landmark: enrollment cut RR 1.77; primary-outcome change RR 1.38; postponement RR 1.02 | Same population as TP and uses record history, but asks a different question (in-trial signals). Its base rate (19.8%) is the closest published comparator. Code and the sampled version data are on Zenodo ([doi:10.5281/zenodo.23457680](https://doi.org/10.5281/zenodo.23457680); code MIT, data public domain). |
| **New:** Ma et al. 2025, Sci Rep 15:3879 ([doi](https://doi.org/10.1038/s41598-025-88400-x)) | Terminated for accrual reasons vs completed (manual labels from termination text) | ClinicalTrials.gov XML, Sep 2022; US interventional trials started 1995–2022; 53,263 modeled | 87 design features plus MeSH and description embeddings; stated as pre-start information, but as-registered vs latest not stated (enrollment, sites) | **Temporal**, five discovery/validation pairs by start year | **Yes**: Brier; isotonic, Platt and spline recalibration (validation Brier 0.274 to 0.068 after isotonic) | Prospective validation AUC 0.737 | Covers temporal evaluation and calibration for a sub-target (accrual-related termination). |
| **New:** Iannantuono et al. 2026, The Breast 90:104931 ([doi](https://doi.org/10.1016/j.breast.2026.104931), [PMC13629340](https://pmc.ncbi.nlm.nih.gov/articles/PMC13629340/)) | Terminated or withdrawn vs completed | AACT, breast cancer trials started 2001–2025; n = 5,251 | Phase, recruiting centers, purpose, sponsor, region. Timing not reported | Internal bootstrap only | Calibration plot and Brier 0.19 | AUC 0.60 | Single disease area; includes reason breakdown (section 3). |
| **New:** Yue, Xing, Chen and Fu 2024, TrialEnroll, arXiv ([2407.13115](https://arxiv.org/abs/2407.13115)) | Enrollment success (label definition not given in the part read) | 31,094 ClinicalTrials.gov trials | Eligibility text and LLM-generated drug and disease descriptions, embedded with BioBERT | Temporal, cutoff 1 Jan 2015 | Not seen | PR-AUC 0.70, ROC-AUC 0.735 | Bears on shortfall (D1). LLM use is text generation for embeddings, not structured extraction. |
| **New:** Chen et al. 2025, TrialBench, Sci Data 12:1564 ([doi](https://doi.org/10.1038/s41597-025-05680-8), [arXiv 2407.00631](https://arxiv.org/abs/2407.00631)) | Eight tasks, including failure-reason identification (enrollment, safety, efficacy; business-decision trials excluded) | ClinicalTrials.gov records before Feb 2024 | Not checked | Not checked | Not checked | Not checked | Read only through search snippets. Shows reason classification framed as a prediction task. |
| **New:** Protocol-level predictors of discontinuation, Research Square 2025 ([doi](https://doi.org/10.21203/rs.3.rs-7013772/v1)), not peer reviewed | Time to discontinuation | 40,677 interventional trials registered 2015–2025 | Structured protocol metadata. Timing not checked | Not checked | Not checked | C-index (value not seen) | **Unverified**: authors and details not read; abstract seen only through an index page. |

## 3. Termination-reason taxonomies and breakdowns

### Published schemes

| Source | Population | Scheme | Reported mix |
|---|---|---|---|
| Williams et al. 2015 | 905 terminated trials with posted results, Feb 2013 | Based on trial data (efficacy and toxicity combined) vs other reasons, with eight subcategories, plus "not provided" | Trial data 21%; other reasons 68%; not provided 10%. Within "other": insufficient accrual 57%, business/strategic 12%, administration/conduct 9%, external information 8%, funding 6%, product withdrawal 3%, drug supply 3%, uninformative 2% |
| Pak, Rodriguez and Roth 2015 (preprint) | 3,122 terminated trials | Hand-built categories (funding, ethics, business, safety, efficacy, others); reasons grouped as negative, neutral and so on | Safety 6.2%, failure to show efficacy 10.8%. Razuvayevskaya et al. report 54.5% neutral |
| Razuvayevskaya et al. 2024 | About 28,500 withdrawn, terminated or suspended trials before Nov 2021 | 17 multi-label classes (up to three per trial): Another_Study, Business_Administrative, Covid19, Endpoint_Met, Ethical_Reason, Insufficient_Data, Insufficient_Enrollment, Interim_Analysis, Invalid_Reason, Logistics_Resources, Negative, No_Context, Regulatory, Safety_Sideeffects, Study_Design, Study_Staff_Moved, Success | Insufficient enrollment 36.7%; negative (efficacy/futility) 7.6%; safety 3.4%; COVID-19 about 5%. Negative reasons more likely in Phase II (OR 1.9) and III (OR 2.6); 48% of stopped trials were oncology. Class definitions are in supplementary tables not read here |
| Bowling, Cocucci, Koo and Harrison 2025 (authors from a press release; supplement read) | 3,180 terminated industry Phase II/III trials, 2013–2023 | Efficacy, safety, operational, strategy, business, enrollment; one label per trial by precedence efficacy > safety > operational > strategy > business > enrollment | Strategy and business combined 36% (secondary report; not seen in the supplement), efficacy 24%, enrollment 18% |
| Yerunkar et al. 2026 | 367 terminated trials from German and Californian academic centres | Scientific vs non-scientific; scientific takes precedence when both are given | Non-scientific 66% (low accrual the most common), scientific 22% (futility the most common), none given 10% |
| Iannantuono et al. 2026 | Terminated or withdrawn breast cancer trials | Poor accrual, sponsor/strategic, operational/management, safety, regulatory, scientific, inefficacy, other | Poor accrual 39%, sponsor/strategic 22%, operational 13%; kappa 0.80 |
| TrialBench (Chen et al. 2025) | Benchmark task | Enrollment, safety, efficacy; business decisions excluded as unpredictable | Not read |

Breakdowns by therapeutic area are reported in Razuvayevskaya et al. (oncology, respiratory and others) and in disease-specific studies. Phase breakdowns are in Razuvayevskaya et al. (odds ratios) and Iannantuono et al.

### Mapping to the proposed eight categories

Proposed categories: enrollment/accrual (E), business/strategic (B), safety (S), efficacy/futility (F), funding (Fu), logistics/sites (L), regulatory (R), other/unclear (O).

| Published class | Maps to | Fit |
|---|---|---|
| Insufficient_Enrollment; Williams "insufficient accrual"; Bowling "enrollment" | E | Clean |
| Business_Administrative; Williams "business/strategic"; Bowling "strategy" and "business" | B | Clean, but Business_Administrative may also hold funding and administrative reasons (no definitions read) |
| Safety_Sideeffects; Bowling "safety" | S | Clean |
| Negative; Bowling "efficacy"; Yerunkar "futility" | F | Clean |
| Williams "funding" | Fu | Clean. Razuvayevskaya has no separate funding class, and Bowling appears to fold funding into business |
| Logistics_Resources, Study_Staff_Moved; Williams "trial administration or conduct" and "drug supply"; Bowling "operational" | L | Mostly clean. Drug supply and product withdrawal could go to L or B |
| Regulatory | R | Clean |
| Invalid_Reason, No_Context; Williams "uninformative" and "not provided" | O | Clean. "Not provided" may be worth keeping apart from "unclear", as Williams does |
| Williams "trial data" (efficacy and toxicity combined) | S or F | Williams could not separate them; a combined case is common |
| **Another_Study; Williams "external information"** (competitor results, change in standard of care) | none | **Gap**: about 8% of Williams' non-data reasons |
| **Covid19** | none | **Gap**: about 5% of stops in Razuvayevskaya et al.; relevant to 2020–2021 trials |
| **Endpoint_Met, Success, Interim_Analysis** (stopped early for success or after a planned interim) | none | **Gap**: these are not failures; folding them into F or O would mislabel them |
| **Study_Design** | none (L or O) | Gap or merge |
| Ethical_Reason, Insufficient_Data | O | Fits as "other", though small classes may be worth keeping |

Design choices from published schemes that bear on the labeling guide: single label with a precedence rule (Bowling; Yerunkar) vs multi-label (Razuvayevskaya allows up to three); whether efficacy and safety can be separated when the text gives a benefit-risk reason (Williams could not); and a released, labeled reason set (about 3,750 reasons, Apache-2.0) that could serve as an external comparison for the classifier.

## 4. Base rates

| Source | Population | Definition and denominator | Rate |
|---|---|---|---|
| Kullman 2026 (preprint) | Industry Phase 2, 2/3 and 3 drug trials started 2014–2021, status as of Oct 2026 | Terminated / (terminated + completed), random sample of 3,985 | **19.8%** |
| Kaushik 2026 (abstract) | AACT interventional trials with a terminal status | "Discontinued" / terminal-status trials; status mix not defined | 18.5% |
| Kavalci and Hartshorn 2023 | Interventional trials in ClinicalTrials.gov, 2022 (citing another source) | Terminated / interventional trials | 14.5% |
| Kavalci and Hartshorn 2023 | Their modeling set, post-2011 registrations | Completed vs terminated or withdrawn | About 15:85 |
| Ma et al. 2025 | US interventional trials started 1995–2022 | Terminated / (terminated + completed), before excluding outlier completed trials: 7,965 / 57,846 | 13.8% (computed); accrual-related only 5.6% |
| Williams et al. 2015 | Trials with posted results, Feb 2013 | Terminated (at least one enrolled) / trials with results | 12% |
| Elkin and Zhu 2021 | ClinicalTrials.gov, May 2019 | Terminated / all records | 5.6%; 11.5% stated for the filtered completed + terminated set (the counts give 10.3%) |
| Iannantuono et al. 2026 | Breast cancer trials, 2001–2025 | Terminated or withdrawn / (that + completed) | Industry 26.1%; Phase 2 32.5%; Phase 3 17.9% |

A rate of about 14 to 19% holds for broad populations. For the closest population (industry Phase 2/3, mid-2010s starts, completed + terminated denominator) the published figure is about 20%. Rates differ mainly by denominator (all records, terminal statuses, or completed + terminated), whether withdrawn is counted, and era.

## 5. Enrollment shortfall and eligibility extraction

### Shortfall
- Carlisle et al. (2015) defined unsuccessful accrual as termination for failed accrual or completion with under 85% of target enrollment. Among Phase 2 and 3 trials closed in 2011, 19% met it. Which registry version supplied the target was not checked (full text not reachable).
- Yerunkar et al. (2026) defined anticipated enrollment as the estimate in the first record version on or after the start date (via `cthist`), and the degree of enrollment as actual over anticipated: 37–39% for terminated trials, 83–96% for completed.
- Kullman (2026) treats an enrollment cut of 20% or more during the trial as a signal of later termination, which matters if shortfall and termination are both targets: they are linked through the same enrollment field.
- Predicted shortfall-type targets: Ma et al. (2025, accrual-related termination; temporal validation and calibration) and TrialEnroll (2024, enrollment success; label definition not read). No study found predicts a continuous actual-over-anticipated ratio against an as-registered target.
- Definitions differ on which anticipated value counts: at registration, or first version on or after start. The two can differ when trials register before starting.

### Eligibility extraction
- Rule-based and machine-learning pipelines: EliIE (Kang et al. 2017; OMOP-based, end-to-end accuracy 0.71) and Criteria2Query (Yuan et al. 2019; F1 0.80 for entities and relations).
- LLM extraction: GPT-4 to JSON for oncology matching (Wong et al. 2023); conversion of criteria to OMOP SQL with hallucination rates of 21–50% across models (Lee et al. 2025); JSON-schema validation of LLM outputs for matching (arXiv 2312.09958). These target matching or cohort queries, not features for termination prediction.
- Public annotated datasets that could serve as an external check:
  - **Chia** (Kury et al. 2020): 1,000 interventional **Phase IV** trials, 12,409 criteria, 41,487 entities of 15 types. License CC BY 4.0 according to a secondary source; check figshare before use. Its Phase IV population differs from TP's Phase 2/3.
  - **Leaf Clinical Trials corpus** (Dobbins et al. 2022): over 1,000 eligibility descriptions with granular labels extending EliIE and Chia. License **unverified**.
  - Neither annotates the trial-level features planned here (counts of criteria, biomarker requirements, prior-therapy requirements, organ-function thresholds), so they could check entity-level extraction but not the features directly.

## 6. COVID-era handling in published termination studies

| Source | Covers 2020–2021? | Handling |
|---|---|---|
| Elkin and Zhu 2021 | No (data May 2019) | n/a |
| Kavalci and Hartshorn 2023 | Yes (snapshot Jul 2022) | Not reported |
| Ma et al. 2025 | Yes (validation pair 2021–22) | Not found in the part read |
| Kaushik 2026 | Likely | Not described in the abstract |
| Kullman 2026 | Yes (starts 2014–2021) | Not described in what was read |
| Iannantuono et al. 2026; Yerunkar et al. 2026 | Yes / partly | Not addressed |
| Razuvayevskaya et al. 2024 | Yes | Explicit COVID-19 reason class (447 added training examples; about 5% of stops; rare in oncology, highest in respiratory) |
| Gaudino et al. 2020 (JACC research letter) | Jan–May 2020 | Reported that the rate of stopped non-COVID trials nearly doubled compared with the prior two years (read through a news summary; letter not opened) |

No termination-prediction study found sets out a rule for COVID-era trials. Published practice is mostly silence. The one explicit treatment is a reason category, not an exclusion.

## 7. References

"Checked" means the identifier's page was opened in this review. "Index" means the identifier was confirmed from a bibliographic index or search record but the full page was not read. "Unverified" gives the reason.

1. Bowling H, Cocucci A, Koo DCE, Harrison RK. Analysis of phase II and phase III clinical trial terminations from 2013 to 2023. Nat Rev Drug Discov (2025). https://doi.org/10.1038/d41573-025-00208-6. Supplement checked; author list from a press release.
2. Carlisle B, Kimmelman J, Ramsay T, MacKinnon N. Unsuccessful trial accrual and human subjects protections. Clin Trials 12(1):77–83 (2015). https://doi.org/10.1177/1740774514558307 ; [PMC4516407](https://pmc.ncbi.nlm.nih.gov/articles/PMC4516407/). Index (PMC page blocked by a browser check).
3. Carlisle BG. Analysis of clinical trial registry entry histories using the novel R package cthist. PLOS ONE (2022). https://doi.org/10.1371/journal.pone.0270909. Index (via the CRAN package page); `cthist` is AGPL-3.
4. Chen J, Hu Y, Cai M, et al. TrialBench: multi-modal AI-ready datasets for clinical trial prediction. Sci Data 12:1564 (2025). https://doi.org/10.1038/s41597-025-05680-8 ; [arXiv 2407.00631](https://arxiv.org/abs/2407.00631). Index.
5. Dobbins NJ, Mullen T, Uzuner Ö, Yetisgen M. The Leaf Clinical Trials corpus. Sci Data 9:490 (2022). https://doi.org/10.1038/s41597-022-01521-0. Index; license unverified.
6. Elkin ME, Zhu X. Predictive modeling of clinical trial terminations using feature engineering and embedding learning. Sci Rep 11:3446 (2021). https://doi.org/10.1038/s41598-021-82840-x ; [PMC7876037](https://pmc.ncbi.nlm.nih.gov/articles/PMC7876037/). Checked (publisher PDF).
7. Fu T, Huang K, Xiao C, Glass LM, Sun J. HINT: Hierarchical interaction network for clinical-trial-outcome predictions. Patterns 3(4):100445 (2022). https://doi.org/10.1016/j.patter.2022.100445 ; [arXiv 2102.04252](https://arxiv.org/abs/2102.04252). arXiv checked; DOI index.
8. Gaudino M, et al. Effects of the COVID-19 pandemic on active non-COVID clinical trials. J Am Coll Cardiol 76(13):1605–1606 (2020). https://doi.org/10.1016/j.jacc.2020.07.051. Index; full author list not checked.
9. Geletta S, Follett L, Laugerman M. Latent Dirichlet Allocation in predicting clinical trial terminations. BMC Med Inform Decis Mak 19:242 (2019). https://doi.org/10.1186/s12911-019-0973-y ; [PMC6882341](https://pmc.ncbi.nlm.nih.gov/articles/PMC6882341/). Checked.
10. Iannantuono GM, Daniele G, Mastrantoni L, et al. Early termination of clinical trials enrolling patients with breast cancer. The Breast 90:104931 (2026). https://doi.org/10.1016/j.breast.2026.104931 ; [PMC13629340](https://pmc.ncbi.nlm.nih.gov/articles/PMC13629340/). Checked.
11. Jin S, Chen L, Ding H, Wang M, Yu L. Can artificial intelligence predict clinical trial outcomes? arXiv (2024, v2 2025). https://arxiv.org/abs/2411.17595. Checked (abstract page only).
12. Kang T, Zhang S, Tang Y, et al. EliIE: an open-source information extraction system for clinical trial eligibility criteria. J Am Med Inform Assoc 24(6):1062–1071 (2017). https://doi.org/10.1093/jamia/ocx019 ; [PMC6259668](https://pmc.ncbi.nlm.nih.gov/articles/PMC6259668/). Index.
13. Kaushik S. What are we actually predicting? A leakage audit of clinical trial outcome prediction. NeurIPS 2026 WiML poster (2026). https://neurips.cc/virtual/2026/163735. Checked (abstract only); no DOI or arXiv ID found; not peer reviewed.
14. Kavalci E, Hartshorn A. Improving clinical trial design using interpretable machine learning based prediction of early trial termination. Sci Rep 13:121 (2023). https://doi.org/10.1038/s41598-023-27416-7 ; [PMC9813129](https://pmc.ncbi.nlm.nih.gov/articles/PMC9813129/). Checked.
15. Kullman L. Enrollment cuts and primary-outcome changes, not completion-date delays, predict the termination of industry phase 2–3 drug trials: a landmark analysis of ClinicalTrials.gov version histories. Research Square preprint (2026). https://doi.org/10.21203/rs.3.rs-11447828/v1. Checked; not peer reviewed. Code and data: https://doi.org/10.5281/zenodo.23457680 (code MIT, data public domain; checked).
16. Kury F, Butler A, Yuan C, et al. Chia, a large annotated corpus of clinical trial eligibility criteria. Sci Data 7:281 (2020). https://doi.org/10.1038/s41597-020-00620-0 ; [PMC7452886](https://pmc.ncbi.nlm.nih.gov/articles/PMC7452886/). Index; publisher page failed to load; license from a secondary source.
17. Lee et al. Large language models for automating clinical trial criteria conversion to OMOP CDM queries. JMIR Med Inform 13:e71252 (2025). https://doi.org/10.2196/71252. Index; full author list not checked.
18. Ma S, Wang Y, Wagner J, et al. Predicting accrual success for better clinical trial resource allocation. Sci Rep 15:3879 (2025). https://doi.org/10.1038/s41598-025-88400-x. Checked.
19. Pak TR, Rodriguez M, Roth FP. Why clinical trials are terminated. bioRxiv (2015). https://doi.org/10.1101/021543. Index (abstract via search only).
20. Protocol-level predictors of clinical trial discontinuation: a survival analysis using structured registry metadata. Research Square preprint (2025). https://doi.org/10.21203/rs.3.rs-7013772/v1. **Unverified**: authors and content not read.
21. Qi H, Yang W, Zou W, Hu Y. A clinical trial termination prediction model based on denoising autoencoder and deep survival regression. Quant Biol 12(2):205–214 (2024). https://doi.org/10.1002/qub2.43 ; [PMC12806306](https://pmc.ncbi.nlm.nih.gov/articles/PMC12806306/). Checked.
22. Razuvayevskaya O, Lopez I, Dunham I, Ochoa D. Genetic factors associated with reasons for clinical trial stoppage. Nat Genet 56:1862–1867 (2024). https://doi.org/10.1038/s41588-024-01854-z ; [PMC11387188](https://pmc.ncbi.nlm.nih.gov/articles/PMC11387188/). Checked. Data: https://huggingface.co/datasets/opentargets/clinical_trial_reason_to_stop (Apache-2.0, checked); model: https://huggingface.co/opentargets/clinical_trial_stop_reasons (Apache-2.0).
23. Wang Z, Theodorou B, Fu T, Xiao C, Sun J. PyTrial: machine learning software and benchmark for clinical trial applications. arXiv (2023). https://arxiv.org/abs/2306.04018. Checked (abstract page).
24. Williams RJ, Tse T, DiPiazza K, Zarin DA. Terminated trials in the ClinicalTrials.gov results database. PLOS ONE 10(5):e0127242 (2015). https://doi.org/10.1371/journal.pone.0127242 ; [PMC4444136](https://pmc.ncbi.nlm.nih.gov/articles/PMC4444136/). Checked.
25. Wong C, et al. Scaling clinical trial matching using large language models: a case study in oncology. MLHC 2023, PMLR 219. https://arxiv.org/abs/2308.02180. Index.
26. Yerunkar SS, Carlisle BG, Franzen DL, Salholz-Hillel M, Strech D, Schorr SG. Exploring scalable assessment methods for terminated trials in ClinicalTrials.gov. PLOS ONE 21(4):e0346608 (2026). https://doi.org/10.1371/journal.pone.0346608. Checked.
27. Yuan C, Ryan PB, Ta C, et al. Criteria2Query: a natural language interface to clinical databases for cohort definition. J Am Med Inform Assoc 26(4):294–305 (2019). https://doi.org/10.1093/jamia/ocy178 ; [PMC6402359](https://pmc.ncbi.nlm.nih.gov/articles/PMC6402359/). Index.
28. Yue L, Xing S, Chen J, Fu T. TrialEnroll: predicting clinical trial enrollment success with deep & cross network and large language models. arXiv (2024). https://arxiv.org/abs/2407.13115. Checked (partly read).
29. Distilling large language models for matching patients to clinical trials. arXiv (2023). https://arxiv.org/abs/2312.09958. Index; cited only for JSON-schema validation of LLM output; authors not checked.

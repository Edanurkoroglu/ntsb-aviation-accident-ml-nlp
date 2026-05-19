# Research Gap Analysis for a Q1-Level NTSB Aviation Accident ML/NLP Article

**Project context:** NTSB aviation accident analysis using machine learning, deep learning, and natural language processing  
**Basis of analysis:** `literature-analysis.md`, project `Readme.md`, and a limited current-source check of key aviation ML/NLP papers and official data portals  
**Date:** 19 May 2026

---

## 1. Source Integrity Note

The literature file is strong as a critical reading document, but it has one issue that should be fixed before manuscript writing: the detailed reviews of Papers 1-10 and the comparative registry table do not describe the same first ten papers. For example, the detailed Paper 1 is Aboulola (2024), while the registry table lists Chairmadurai et al. (2024). This does not invalidate the gap synthesis, but it weakens traceability.

For the research gap analysis below, I rely primarily on the detailed paper-by-paper reviews and on the final gap synthesis in `literature-analysis.md`. The registry table should be corrected later so that paper numbers, author names, and claims are fully aligned.

---

## 2. Executive Diagnosis

The reviewed literature shows a clear opportunity for a Q1-level contribution, but the novelty should not be framed as "we apply machine learning to NTSB data." That claim is no longer strong enough. Several studies already use NTSB, ATSB, FAA, ASRS, or road/rail safety datasets with classical ML, LSTM models, transformers, topic modelling, XAI, and imbalance handling.

The defensible Q1-level gap is more specific:

> No reviewed study provides an externally validated, imbalance-aware, explainable, multimodal aviation accident model that jointly uses NTSB structured fields, long-form investigation narratives, NLP-derived entities/topics, and cross-registry validation while evaluating both predictive performance and explanation reliability.

The strongest publishable direction is therefore not a single new classifier. It is an integrated empirical study that combines:

1. Contemporary NTSB data, preferably 2008-2024 or another clearly justified modern window.
2. Narrative NLP plus structured accident fields.
3. Long-context/domain-adapted transformer representations.
4. Explicit imbalance benchmarking.
5. Cross-registry or at least temporal external validation.
6. Feature-level and token-level explainability with stability checks.
7. Expert-aligned evaluation for safety interpretability.

---

## 3. Core Research Gaps

| Gap | What the literature currently does | Why it is insufficient | Q1-level opportunity |
|---|---|---|---|
| Data integration gap | NTSB narratives are used in LSTM, transformer, STM, and topic studies; structured fields are used in severity and Bayesian network studies. | Narrative and structured fields are rarely modelled together, and when multiple registries are used, the analysis is usually structured-only. | Build a multimodal NTSB pipeline combining structured fields, long narratives, event sequences, topic features, entity features, and optional KG-derived features. |
| Generalisation gap | Most aviation studies are NTSB-only, ATSB-only, or single-source. Omrani et al. cover NTSB/TSB/ATSB but without narrative NLP. | Single-registry results may learn regulator-specific vocabulary, reporting conventions, and field definitions. | Use temporal validation inside NTSB and external validation or transfer testing on ASRS, ATSB, or TSB where target harmonisation is possible. |
| Method gap | Existing aviation NLP includes word embeddings + LSTM, BERT + Bi-LSTM-CRF, LDA/STM, and one standard transformer for probable-cause generation. | There is limited comparison against long-context transformers, domain-adaptive pretraining, contextual topic models, and LLM-assisted feature extraction. | Benchmark TF-IDF/LSTM/STM against Longformer, BigBird, DeBERTa/RoBERTa-style encoders, sentence-transformer embeddings, BERTopic, and LLM-assisted NER or summarisation. |
| Imbalance gap | Aviation severity classes are imbalanced, but aviation studies rarely benchmark imbalance methods. ATSB work uses VAE; road studies compare CTGAN, resampling, and cost-sensitive learning. | Accuracy-heavy evaluation can hide poor detection of fatal, serious, or rare-cause cases. Synthetic data quality may not translate into better classification. | Run an aviation-specific imbalance benchmark: class weighting, focal loss, Balanced RF, SMOTE variants for tabular features, CTGAN/VAE for structured data, and cost-sensitive LightGBM/CatBoost. |
| Explainability gap | SHAP is common in road safety and one ATSB paper, but NTSB narrative models rarely provide token-level or interaction-level explanations. | Safety stakeholders need explanations for both structured risk factors and the narrative phrases that drive predictions. | Combine SHAP for tabular models, Integrated Gradients or TextSHAP for transformer models, SHAP interaction values for structured features, and explanation-stability analysis. |
| Causal interpretation gap | XAI papers warn that SHAP and related methods are correlational, but few studies operationalise this warning. | Accident prevention decisions require caution: predictive importance is not automatically causal importance. | Report XAI as decision support, not causal proof. Add causal sanity checks, temporal leakage checks, counterfactual probes, and expert review of explanation plausibility. |
| Knowledge representation gap | Hazard NER and Neo4j KG work exists, but it is not connected to severity prediction. Topic modelling and WCN work are descriptive. | Extracted entities/topics remain analyst-facing artefacts rather than predictive signals. | Build a closed-loop pipeline where aviation entities, topics, and risk-factor graph features feed severity/cause models and are also used to explain predictions. |
| Evaluation gap | Many papers use random train/test splits, limited baselines, no statistical tests, and little calibration or expert evaluation. | Q1 reviewers will challenge leakage, overfitting, class imbalance, and weak practical validity. | Use chronological splits, external tests, confidence intervals, significance tests, calibration metrics, per-class diagnostics, and aviation-domain expert evaluation. |

---

## 4. Strongest Article Concept

**Proposed working title**

> Explainable Cross-Registry Multimodal Learning for Aviation Accident Severity and Probable-Cause Analysis from NTSB Narratives

**Core claim**

This study develops and validates an explainable multimodal ML/NLP framework that improves rare-severity and probable-cause modelling by fusing structured aviation accident metadata with long-form investigation narratives, NLP-derived risk entities, and imbalance-aware learning.

**Why this is stronger than the existing literature**

The novelty is not one algorithm. The novelty is the full configuration:

- NTSB narrative text plus structured fields.
- Long-context transformer representations instead of only LSTM, TF-IDF, LDA, or STM.
- Explicit imbalance benchmarking instead of one resampling method.
- Cross-time and cross-registry validation instead of a single random split.
- Feature-level, token-level, and interaction-level explanations.
- Explanation stability and expert review.

This combination is not covered by any single reviewed study.

---

## 5. Recommended Research Questions

**RQ1 - Multimodal value**

Do models that combine NTSB structured fields with narrative-derived NLP features outperform structured-only and text-only baselines for accident severity, aircraft damage, fatality, or probable-cause category prediction?

**RQ2 - Long-context NLP**

Do long-context or domain-adapted transformer models improve performance over TF-IDF, LSTM, STM, and conventional BERT-style baselines on long NTSB investigation narratives?

**RQ3 - Imbalance handling**

Which imbalance strategy gives the best rare-class performance for fatal, serious, or high-severity aviation outcomes: class weighting, focal loss, SMOTE-family resampling, CTGAN/VAE augmentation, or cost-sensitive gradient boosting?

**RQ4 - Generalisability**

How much performance degrades when a model trained on NTSB data is evaluated on later NTSB years or harmonised external sources such as ATSB, TSB, or ASRS?

**RQ5 - Explainability and trust**

Are model explanations stable across random seeds, temporal splits, and imbalance methods, and do aviation-domain experts judge the explanations as plausible and useful?

---

## 6. Testable Hypotheses

**H1.** Multimodal models using both structured fields and narrative embeddings will outperform unimodal baselines in macro-F1, balanced accuracy, and rare-class recall.

**H2.** Long-context transformer encoders will outperform LSTM and TF-IDF baselines on narrative-heavy prediction tasks, especially for long reports and compound failure cases.

**H3.** Cost-sensitive gradient boosting will be a strong baseline and may outperform generative oversampling despite lower synthetic-data complexity.

**H4.** Cross-registry transfer performance will decline relative to within-NTSB testing, but narrative-derived semantic features and domain adaptation will reduce the transfer gap.

**H5.** Explanation rankings will vary across imbalance strategies; stable explanations will be more defensible for safety analysis than explanations from the single best accuracy model.

---

## 7. Recommended Experimental Design

### 7.1 Dataset Strategy

Use a contemporary NTSB aviation window, preferably **2008-2024**, because NTSB's current public dashboard is organised around 2008-2024 and CAROL is the current query route for cases after 2008. A longer window can be used only if field availability and narrative completeness are audited.

Recommended data sources:

- **Primary:** NTSB aviation accident database / CAROL.
- **Temporal external test:** latest closed NTSB years not used in training.
- **Optional external validation:** TSB ASIS, ATSB aviation occurrences, and ASRS narratives, depending on target harmonisation.

Important inclusion rule:

- Use only closed/final reports for targets involving probable cause.
- Do not use probable-cause text as an input feature when predicting probable cause, severity, or causal category.
- Avoid known leakage fields when predicting severity or damage. For example, aircraft damage should not be used as a predictor if the target is damage or a target that is mechanically downstream of damage.

### 7.2 Target Variables

A Q1 paper should avoid relying on a single easy target. Recommended target hierarchy:

1. **Primary target:** ordinal severity or injury severity.
2. **Secondary targets:** aircraft damage, fatality presence, accident vs incident, or probable-cause category.
3. **Optional generative target:** probable-cause statement generation or evidence-grounded probable-cause summarisation.

If severity classes are sparse, use both:

- A multiclass setup for comparability.
- An ordinal setup to respect severity ordering.

### 7.3 Feature Sets

Build explicit feature groups so ablation results are interpretable:

| Feature group | Examples |
|---|---|
| Structured fields | year, aircraft category, operation type, purpose of flight, phase of flight, weather, engine type, location, amateur-built flag |
| Narrative text | synopsis, full narrative, analysis narrative, factual narrative |
| Event sequence | coded event sequence fields where available |
| Topic features | STM topics, BERTopic topics, contextual topic probabilities |
| Entity features | aircraft component, weather phenomenon, human factor, maintenance action, flight phase, system failure |
| Graph features | KG degree, centrality, entity co-occurrence, risk-factor coupling |

### 7.4 Model Families

Use a layered benchmark instead of only deep learning:

| Model tier | Candidate models |
|---|---|
| Classical structured baselines | Logistic Regression, SVM, Random Forest |
| Gradient boosting baselines | XGBoost, LightGBM, CatBoost |
| Text baselines | TF-IDF + SVM/LightGBM, word2vec/LSTM, GRU |
| Topic baselines | LDA/STM + classifier, BERTopic + classifier |
| Transformer models | BERT/RoBERTa/DeBERTa, Longformer/BigBird for long reports |
| Multimodal fusion | Late fusion, stacking, gated fusion, tabular + text neural fusion |
| Optional generative models | BART/T5/LongT5-style seq2seq, retrieval-augmented probable-cause generation |

### 7.5 Imbalance Benchmark

Do not use only SMOTE. Compare:

- Class weighting.
- Focal loss for neural models.
- Balanced Random Forest.
- Cost-sensitive LightGBM/CatBoost.
- Random over/under-sampling.
- SMOTE/Borderline-SMOTE only for appropriate low-dimensional tabular spaces.
- CTGAN or VAE for structured minority-class generation.

For high-dimensional transformer embeddings, avoid naive SMOTE unless it is explicitly justified and tested, because synthetic interpolation in embedding space may create misleading minority samples.

### 7.6 Validation Design

Minimum credible design:

- Chronological split, for example train 2008-2018, validation 2019-2020, test 2021-2024.
- Alternative: train 2008-2019, validation 2020-2021, test 2022-2024.
- Group by accident/event ID to prevent duplicate leakage.
- Report confidence intervals through bootstrap resampling.
- Use statistical comparison tests for core model comparisons.
- Add an external validation experiment if target mapping is feasible.

Avoid a single random 80/20 or 90/10 split as the main evidence. That design is too weak for a safety-critical Q1 submission.

### 7.7 Metrics

Use metrics that expose rare-class performance:

- Macro-F1.
- Balanced accuracy.
- Per-class precision, recall, and F1.
- G-mean.
- PR-AUC for rare severe/fatal classes.
- Matthews correlation coefficient.
- Ordinal MAE or quadratic weighted kappa for ordered severity.
- Calibration metrics: Brier score and expected calibration error.
- Confusion matrices by operation type, aircraft category, and year.

For generation:

- BERTScore, ROUGE, BLEU as automatic metrics.
- Expert-rated faithfulness, completeness, harmful omission, and usefulness.
- Retrieval-grounded factuality checks if RAG is used.

---

## 8. Explainability Plan

A publishable XAI section should be more than one SHAP plot.

Recommended explanation layers:

1. **Global structured explanations:** SHAP summary plots for LightGBM/CatBoost and multimodal fusion outputs.
2. **Local structured explanations:** per-accident SHAP waterfall plots for severe/fatal predictions.
3. **Text explanations:** Integrated Gradients, attention rollout with caution, or TextSHAP-style token attribution.
4. **Interaction analysis:** SHAP interaction values for key structured variables such as phase of flight, weather, aircraft category, operation type, and pilot/maintenance indicators.
5. **Stability analysis:** rank-correlation of top features across seeds, temporal splits, and imbalance methods.
6. **Expert review:** aviation-domain experts judge whether explanations identify plausible accident factors and whether any important factor is missing.

Critical wording:

- SHAP, attention, and token attribution should be described as explanatory evidence for model behaviour, not as causal proof.
- Counterfactual examples should be used carefully and should avoid impossible aviation scenarios.

---

## 9. Contribution Statement Suitable for a Q1 Article

A strong manuscript can claim four contributions:

1. **Multimodal aviation safety modelling:** A unified NTSB pipeline that fuses structured metadata, long narratives, NLP-derived topics/entities, and optional graph features.
2. **Aviation-specific imbalance benchmark:** A systematic comparison of cost-sensitive, resampling, and generative augmentation methods for rare aviation severity outcomes.
3. **Cross-time and cross-registry validation:** Evidence about whether NTSB-trained models generalise over time and across regulator/reporting contexts.
4. **Robust explainability:** Joint feature-level and token-level explanations with interaction, stability, and expert-plausibility evaluation.

This contribution stack is more defensible than claiming novelty from "using transformers" or "using SHAP" alone.

---

## 10. Minimum Viable Q1 Study vs. Ambitious Study

### Minimum viable Q1 study

If scope must be controlled, use this design:

- NTSB 2008-2024.
- Target: ordinal injury severity or fatality/serious severity.
- Models: LightGBM/CatBoost, TF-IDF + SVM, LSTM, Longformer, multimodal late fusion.
- Imbalance: class weights, focal loss, Balanced RF, cost-sensitive LightGBM, SMOTE/CTGAN/VAE where appropriate.
- Validation: chronological split plus bootstrap confidence intervals.
- XAI: SHAP + Integrated Gradients + explanation stability.

### Ambitious Q1 study

If time and data access permit:

- Add ATSB and TSB external validation.
- Add ASRS as a pretraining or domain-adaptation corpus rather than direct severity test data, because ASRS is voluntary and may not share the same target labels.
- Add hazard NER and a knowledge graph.
- Add expert evaluation of explanations and generated probable-cause summaries.
- Release code, schema, and reproducible preprocessing scripts.

---

## 11. Risks Reviewers Will Challenge

| Risk | Why it matters | Mitigation |
|---|---|---|
| Data leakage | Accident reports contain fields that may encode the target directly. | Build a leakage audit table and exclude target-proxy fields. |
| Imbalanced classes | High accuracy may hide poor severe/fatal recall. | Use macro-F1, balanced accuracy, G-mean, PR-AUC, and per-class diagnostics. |
| Weak validation | Random splits overstate performance in temporal safety data. | Use chronological testing and external validation where possible. |
| Overclaimed XAI | SHAP and attention do not prove causality. | Use cautious wording, stability analysis, and expert review. |
| Registry heterogeneity | NTSB, ATSB, TSB, and ASRS differ in definitions and reporting incentives. | Use harmonised targets, domain adaptation, and separate within-source vs cross-source results. |
| Long-document truncation | BERT-style 512-token limits may omit causal details. | Use long-context models or hierarchical chunking. |
| Synthetic minority artefacts | CTGAN/VAE/SMOTE may improve metrics artificially. | Compare against cost-sensitive baselines and evaluate calibration and external transfer. |

---

## 12. Final Recommended Gap Statement

The literature has advanced from classical structured accident modelling toward NLP, topic modelling, XAI, and early transformer-based probable-cause generation. However, the field still lacks a rigorous aviation-specific benchmark that integrates long-form NTSB narratives with structured accident metadata, handles rare severe outcomes explicitly, validates across time and regulatory contexts, and explains predictions at both feature and token levels. This gap is important because aviation accident reports are narrative-rich, safety-critical, imbalanced, and regulator-specific; models that perform well under random within-source splits may fail on rare severe cases or on reports written under different investigative conventions.

Therefore, the proposed study should position itself as an explainable, imbalance-aware, multimodal, externally validated ML/NLP framework for aviation accident severity and probable-cause analysis. That framing is specific enough to be novel, broad enough for a Q1 audience, and directly supported by the weaknesses identified across the 25 reviewed papers.

---

## 13. Key Sources Checked Beyond `literature-analysis.md`

- NTSB CAROL help page: https://www.ntsb.gov/Pages/carol.aspx
- NTSB Aviation Accident Database and Synopses: https://www.ntsb.gov/Pages/AviationQuery.aspx/AviationQueryHelp.aspx
- NTSB US Civil Aviation Accident Dashboard 2008-2024: https://www.ntsb.gov/safety/StatisticalReviews/Pages/CivilAviationDashboard.aspx
- NASA ASRS Database Online: https://asrs.arc.nasa.gov/search/database.html
- TSB Canada air transportation occurrence data: https://www.tsb.gc.ca/eng/stats/aviation/data-5.html
- Nanyonga et al. (2025), transformer probable-cause generation: https://www.mdpi.com/2673-3951/6/2/27
- Nanyonga, Turhan and Wild (2025), systematic review: https://www.mdpi.com/2413-4155/7/3/124
- Nanyonga et al. (2025), explainable ATSB predictions: https://www.mdpi.com/2226-4310/12/3/223
- Zhang, Srinivasan and Mahadevan (2021), NTSB LSTM prognosis: https://research.polyu.edu.hk/en/publications/sequential-deep-learning-from-ntsb-reports-for-aviation-safety-pr/
- Rose et al. (2022), STM on ASRS and NTSB: https://ideas.repec.org/a/eee/reensy/v224y2022ics0951832022001776.html

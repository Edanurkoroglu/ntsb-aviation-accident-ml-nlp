# Critical Literature Analysis

**Research context:** NTSB Aviation Accident Analysis using Machine Learning and Natural Language Processing
**Reviewer perspective:** Critical academic research assistant — evidence-based, methodologically cautious, and gap-oriented
**Number of papers analyzed:** 25
**Date of analysis:** 19 May 2026

---

## Reading guide

For every paper the analysis follows a fixed template:

1. Bibliographic identity
2. Aim and research question
3. Dataset and sample characteristics
4. Methodological structure
5. Experimental design and evaluation strategy
6. Core findings
7. Contribution to the literature
8. Limitations and weaknesses
9. Strengths and advantages
10. Relevance to my own NTSB / ML-NLP study
11. Remaining literature gap
12. One-sentence literature note
13. Memory card

At the end of the document a **comparative registry table** consolidates every paper into a single row and a **synthesis of literature gaps** for the NTSB-aviation-ML-NLP problem is provided.

---

## Paper 1 — Aboulola (2024) — MobileNet transfer learning + SHAP XAI for traffic-accident severity

**Bibliographic identity.** Aboulola, O. I. (2024). *Improving traffic accident severity prediction using MobileNet transfer learning model and SHAP XAI technique.* PLOS ONE 19(4): e0300640. Journal article, road-safety / explainable deep learning, road-accident severity prediction.

**Aim and research question.** Build a transfer-learning–based severity predictor for road crashes and use SHAP to make the resulting model interpretable. Implicit research question: *Can image-based deep transfer-learning architectures (MobileNet, ResNet, EfficientNet, Xception, InceptionV3) outperform classical neural baselines (MLP, CNN, LSTM) on tabular crash data, and can SHAP make their predictions trustworthy?*

**Dataset and sample.** New Zealand Crash Analysis System (CAS), publicly available on Kaggle. Tabular data converted to image representations to enable CNN-based transfer learning. Class distribution is imbalanced (severity is typically skewed toward minor injuries); the paper does not report rigorous external validation, nor does it use multi-site or cross-country data. Generalisability outside the New Zealand context is therefore unverified; the imaging conversion step risks introducing artefactual structure not present in the original tabular schema.

**Methodological structure.** Eight architectures are benchmarked (MLP, CNN, LSTM, ResNet, EfficientNetB4, InceptionV3, Xception, MobileNet). Transfer learning is the central novelty, and SHAP is added as a post-hoc explainer. The methodological contribution is incremental: applying off-the-shelf vision backbones to non-image data, paired with a now-standard XAI tool. There is no architectural innovation, no domain-specific feature design, no native handling of class imbalance.

**Experimental design.** Accuracy, precision, recall, F1 are reported. Baselines are present but no statistical significance testing, no ablation studies, no external test set, and no cross-validation discussion. The evaluation strategy is therefore convincing in raw accuracy terms but methodologically thin for a safety-critical domain.

**Core findings.** MobileNet achieves the highest reported accuracy at 98.17%; SHAP identifies impactful features. The unusually high accuracy on a tabular safety problem is a warning sign for data leakage or class-imbalance artefacts, and the paper does not interrogate this risk.

**Contribution.** Conceptual: brings XAI into road-crash severity prediction. Methodological: applies CV backbones to non-image data. Data: none new. Applied: argues for trustworthy ML in transport safety. The contribution is *incremental* rather than novel.

**Limitations.** Single-country, single-source dataset; suspicious near-ceiling accuracy that is not stress-tested; no class-imbalance treatment; no external validation; no statistical significance analysis; questionable rationale for converting tabular features into images.

**Strengths.** Clear comparison across many architectures; explicit XAI integration; reproducible public dataset.

**Relevance to my study.** Mostly *methodological reference* for combining XAI with deep learning on accident data. Aviation is structurally different from road traffic, so this paper is a *step to surpass* — my NTSB-aviation-ML-NLP study can be more rigorous via (i) external validation, (ii) text/NLP modalities, (iii) principled imbalance treatment, (iv) domain-specific feature engineering.

**Open gap.** The paper leaves open the gap of (a) external validation on heterogeneous accident registries, (b) text/NLP integration with structured features, (c) treatment of class imbalance under XAI constraints.

**One-sentence literature note.** Aboulola (2024) couples MobileNet transfer learning with SHAP on the New Zealand CAS dataset to predict road-crash severity, reporting 98.17 % accuracy, but the work is single-source, lacks external validation, and reuses image-domain architectures on tabular data without imbalance correction.

**Memory card.**
- Problem: road-crash severity prediction with XAI
- Data: NZ CAS, public, tabular-to-image
- Method: MobileNet + SHAP
- Finding: 98.17 % accuracy
- Contribution: incremental, CV backbones on tabular safety data
- Critical limitation: no external validation, possible imbalance artefacts
- Use for my work: XAI reference, not aviation-specific
- Open gap: external validation, NLP, imbalance handling

---

## Paper 2 — Alawad, Kaewunruen & An (2020) — Decision Trees for railway-station accidents

**Bibliographic identity.** Alawad, H., Kaewunruen, S., An, M. (2020). *Learning from accidents: Machine learning for safety at railway stations.* IEEE Access 8, 633–648. Journal article, rail safety, supervised ML.

**Aim and research question.** Demonstrate that supervised ML — specifically Decision Trees — can classify passenger characteristics involved in fatal station accidents. Implicit research question: *Can a simple, interpretable classifier extract patterns from rail-station fatality data and identify high-risk passenger profiles?*

**Dataset and sample.** UK Rail Safety and Standards Board (RSSB) fatality records — single-country, single-organisation. Sample size is small (case-study scale, hundreds of records). No external validation, no train/validation/test discipline explicitly defended, no resampling.

**Methodological structure.** Classical Decision Tree (J48/C4.5–style). No deep learning, no NLP, no multimodal fusion, no XAI beyond the intrinsic interpretability of trees. The work is more *demonstrational* than *methodologically novel*.

**Experimental design.** Performance reported in classical classification metrics; baseline comparisons are limited; no ablation, no significance testing.

**Core findings.** Decision Tree models can segment station-accident victims by traits (age, gender, behaviour) and identify recurring fatality patterns; the contribution is largely the *demonstration* that ML can be inserted into rail safety pipelines.

**Contribution.** Conceptual: argues for ML in rail safety. Methodological: classical and incremental. Data: none new. Applied: case-study insight for RSSB stakeholders.

**Limitations.** Single-source data, small sample, weak baselines, no imbalance treatment, no external validation, intrinsic-only interpretability without modern XAI (SHAP, LIME). Reproducibility limited; no code or data link.

**Strengths.** Clear application orientation, interpretable model, real-world case study.

**Relevance to my study.** Provides a *theoretical/contextual* anchor for applying ML to transportation safety reports. Aviation parallels are strong but the methodological bar is much lower than what is now expected. My NTSB-aviation work should explicitly *surpass* this paper by using larger samples, NLP on free-text narratives, and modern XAI.

**Open gap.** Insufficient handling of free-text narratives in transportation safety; no transferability of interpretable ML from rail-station to other modes; no integrated text-and-structured-data approach.

**One-sentence literature note.** Alawad et al. (2020) apply Decision Trees to UK RSSB rail-station fatality records to classify passenger traits, demonstrating the feasibility of supervised ML in rail safety but offering only incremental methodological insight and no external validation.

**Memory card.**
- Problem: railway-station accident classification
- Data: UK RSSB, small case study
- Method: Decision Tree (J48/C4.5)
- Finding: feasibility demonstration; passenger-trait patterns
- Contribution: incremental, applied
- Limitation: single-source small dataset, no XAI, no NLP
- Use for my work: methodological baseline, conceptual anchor
- Open gap: NLP on narratives, multi-source generalisation

---

## Paper 3 — Nanyonga, Wasswa, Joiner, Turhan & Wild (2025) — Multi-Head Attention Transformer for NTSB probable-cause generation

**Bibliographic identity.** Nanyonga, A., Wasswa, H., Joiner, K., Turhan, U., Wild, G. (2025). *A multi-head attention-based transformer model for predicting causes in aviation incidents.* Modelling 6(2), 27. Journal article, NLP for aviation safety, generative transformer model.

**Aim and research question.** Move beyond categorical classification (human error / weather / maintenance) and *generate* a narrative probable cause from raw NTSB analysis narratives. Explicit research question: *Can a multi-head attention transformer, trained on NTSB analysis narratives, generate human-like probable-cause statements that are semantically faithful to expert investigators?*

**Dataset and sample.** NTSB analysis narratives paired with probable-cause statements; vocabulary set to 100 000 for each component. 90 / 10 train / test split following a single cited study; no cross-validation, no external validation across other registries (TSB, ATSB), no held-out year. Long-input handling is achieved via 1024-dim embeddings and an 8-encoder / 8-decoder block stack. The narrative-to-cause pairing is treated as a single-source supervised problem; class / topic imbalance in the cause space is not explicitly characterised.

**Methodological structure.** Custom multi-head attention transformer trained from near-scratch (no LLM fine-tuning explicitly reported), 8 attention heads, 8 encoder + 8 decoder layers, embedding dim 1024, dropout 0.1, Adam optimiser (lr 0.001, betas 0.95/0.96), cross-entropy loss, 50 epochs. The novelty is the *generative* framing of probable-cause inference rather than discrete-class prediction; the architecture itself is a standard transformer.

**Experimental design.** Evaluation uses BLEU, ROUGE-1/2/L, BERTScore, and LSA similarity, with mean and standard deviation across the test set. No ablation of architectural choices (head count, depth, embedding dim), no comparison against a strong baseline (LSTM seq2seq, BART, T5, fine-tuned GPT, RAG). No expert-rater human evaluation; semantic faithfulness is purely automatic.

**Core findings.** BERTScore F1 = 0.758 (SD 0.097); BLEU = 0.727 (SD 0.33); ROUGE-L F = 0.556 (SD 0.220); LSA similarity = 0.696. The high standard deviations (BLEU SD 0.33) indicate substantial per-instance variability, suggesting the model is strong on stereotyped causes but unstable on rare or compound failures.

**Contribution.** Conceptual: reframes probable-cause inference as a generation problem rather than classification. Methodological: transformer applied to long-form NTSB narratives end-to-end. Data: uses NTSB but does not release a new corpus. Applied: argues for accelerated investigation pipelines. The contribution is *novel in framing*, *incremental in architecture*.

**Limitations.** No comparison against modern LLM baselines; no external validation across other safety registries; high-variance evaluation metrics not analysed; risk of memorising stylistic patterns of NTSB cause statements; no expert-in-the-loop validation; reproducibility uncertain (no code/data link in extracted portion); 90 / 10 split risks overfitting on a small effective test set; class-imbalance in cause distributions (rare aviation events) not handled.

**Strengths.** Clear, ambitious problem formulation; multi-metric evaluation including modern BERTScore; long-input handling; directly anchored on NTSB.

**Relevance to my study.** *Direct comparison step and basis to surpass.* This is the most thematically aligned paper with my NTSB-aviation-ML-NLP work. My study can outperform on (i) baseline-richness (LLM/RAG/fine-tuned BART comparators), (ii) external validation across NTSB-TSB-ATSB, (iii) expert-rater evaluation of generated causes, (iv) explicit imbalance handling in rare-cause categories, (v) explainability of generated causes via attention attribution and counterfactual probing.

**Open gap.** No expert-aligned semantic validation; no cross-registry generalisation; no integration with structured covariates (aircraft type, flight phase, weather); no explanation layer over the generated cause; no comparison against contemporary LLMs.

**One-sentence literature note.** Nanyonga et al. (2025) reframe NTSB probable-cause inference as a generative task using a custom multi-head attention transformer, achieving BERTScore F1 = 0.758 on long-form narratives, but the work lacks LLM baselines, external validation, expert-rater alignment, and imbalance treatment for rare causes.

**Memory card.**
- Problem: generate probable cause from NTSB narratives
- Data: NTSB analysis narratives + probable causes, 90/10 split
- Method: 8-head, 8-encoder/decoder transformer, dim 1024
- Finding: BERTScore F1 0.758; ROUGE-L F 0.556
- Contribution: novel framing (generation, not classification)
- Limitation: no LLM baseline, no external validation, no expert validation, high SD
- Use for my work: prime comparator; my study aims to exceed in baselines, generalisation, evaluation
- Open gap: expert-aligned and cross-registry evaluation, integration with structured features

---

## Paper 4 — Koteeswaran et al. (2019) — IOCFS feature selection + classical classifiers for FAA accident data

**Bibliographic identity.** Koteeswaran, S., Malarvizhi, N., Kannan, E., Sasikala, S., Geetha, S. (2019). *Data mining application on aviation accident data for predicting topmost causes for accidents.* Cluster Computing 22(S5), S11379–S11399. Journal article, aviation data mining, feature selection.

**Aim and research question.** Identify the most influential attributes contributing to aviation accidents from the FAA AIDS database. Implicit research question: *Can a correlation-based oscillating-search feature selection pipeline isolate the dominant accident-causal attributes, and which classifier best exploits them?*

**Dataset and sample.** FAA accident/incident data system (AIDS), covering 1919–2014, all civil aviation categories. Sample size is large but heterogeneous across nearly a century, raising serious era-shift and label-evolution concerns. No discussion of class imbalance, external validation, or holdout strategy beyond standard train/test.

**Methodological structure.** Correlation-based feature selection (CFS) augmented by an Oscillating Search Technique to yield the proposed *Improved Oscillated Correlation Feature Selection (IOCFS)*. The selected features are pushed into Naïve Bayes, SVM, ANN, k-NN, multiclass classifier, and J48. The contribution is a *feature-selection wrapper*, not a model; the rest of the pipeline is classical.

**Experimental design.** TP rate, FP rate, precision, recall, ROC, accuracy, runtime are reported. Limited ablation (only the feature-selection step). No deep learning, no NLP, no narrative use.

**Core findings.** k-NN with k = 5 obtains the best results on IOCFS-selected features.

**Contribution.** Methodological: a feature-selection variant. Conceptual: reaffirms that small attribute subsets carry most causal signal. Data: none new. Applied: limited.

**Limitations.** Very long temporal span without era-handling; no narrative analysis (FAA narratives are essentially ignored); classical models with weak baselines; reproducibility unclear; no statistical significance testing; large risk of distributional shift between 1919 and 2014.

**Strengths.** Large dataset, broad classifier comparison, integrates feature engineering with classification.

**Relevance to my study.** Provides a *historical/contextual reference* for tabular feature-importance work on aviation accidents. My NTSB-ML-NLP study will *surpass* by (i) exploiting narrative text via modern NLP, (ii) constraining time windows to avoid era-shift, (iii) using interpretable modern XAI rather than feature ranks alone.

**Open gap.** No NLP on narratives, no era-aware modelling, no XAI integration; no end-to-end pipeline that mixes narratives and structured fields.

**One-sentence literature note.** Koteeswaran et al. (2019) propose an Improved Oscillated Correlation Feature Selection on the FAA accident database (1919–2014) and demonstrate that k-NN with k = 5 best exploits the selected features, but the study ignores narratives, treats nearly a century of records as homogeneous, and offers only incremental methodological gain.

**Memory card.**
- Problem: identify dominant attributes for aviation accidents
- Data: FAA AIDS 1919–2014, structured fields only
- Method: IOCFS feature selection + classical classifiers
- Finding: k-NN (k = 5) best with IOCFS features
- Contribution: feature-selection variant
- Limitation: era shift, no narratives, no XAI, no significance testing
- Use for my work: historical comparator only
- Open gap: narrative NLP + era-aware modelling

---

## Paper 5 — Elreedy, Atiya & Kamalov (2024) — Theoretical analysis of SMOTE

**Bibliographic identity.** Elreedy, D., Atiya, A. F., Kamalov, F. (2024). *A theoretical distribution analysis of synthetic minority oversampling technique (SMOTE) for imbalanced learning.* Machine Learning 113, 4903–4923. Journal article, theoretical ML.

**Aim and research question.** Derive the probability distribution of SMOTE-generated samples and verify it empirically. Explicit research question: *Does SMOTE generate synthetic points whose distribution is faithful to the true minority class density?*

**Dataset and sample.** Synthetic densities + empirical estimates; no application to a transportation-safety dataset. The paper is theoretical, not domain-applied.

**Methodological structure.** Closed-form derivation of the SMOTE-induced density and comparison with the true minority distribution. No deep learning, no NLP, no XAI.

**Experimental design.** Empirical verification against analytically computed densities; no downstream classification benchmark.

**Core findings.** SMOTE-generated samples do *not* exactly conform to the true minority distribution; bias depends on local geometry and k-NN neighbour structure.

**Contribution.** Foundational: the first formal density characterisation of SMOTE. Methodological / theoretical, not applied. Highly transferable to any imbalanced-learning study.

**Limitations.** No applied evaluation; transportation-safety practitioners must translate theoretical insights themselves; assumptions of independent minority neighbours may not hold in narrative-derived embeddings.

**Strengths.** Mathematically rigorous; supports principled choice between SMOTE and alternatives such as Borderline-SMOTE, ADASYN, CTGAN, VAE-based resampling, and cost-sensitive learning.

**Relevance to my study.** Provides a *theoretical basis* for justifying or rejecting SMOTE in NTSB-cause modelling. Particularly relevant given that fatal causes are minority classes and my NLP embeddings will exhibit non-isotropic local geometry where SMOTE bias may be severe. Use to *motivate* alternative resampling (CTGAN, VAE) or cost-sensitive learning in the methods section.

**Open gap.** No theoretical analysis of SMOTE under high-dimensional embedding spaces (e.g., BERT, RoBERTa, sentence transformers); no extension to text-derived features; no comparative theoretical treatment of GAN-based oversampling.

**One-sentence literature note.** Elreedy et al. (2024) provide the first formal derivation of the probability distribution of SMOTE-generated samples and show that it deviates from the true minority density, providing a principled basis for adopting non-SMOTE imbalance-handling techniques in high-dimensional safety datasets.

**Memory card.**
- Problem: characterise SMOTE-generated distribution
- Data: synthetic densities
- Method: closed-form derivation + empirical verification
- Finding: SMOTE density ≠ true minority density
- Contribution: foundational theory
- Limitation: no high-dim / text-embedding extension
- Use for my work: justifies non-SMOTE imbalance methods in NTSB study
- Open gap: SMOTE in embedding spaces

---

## Paper 6 — Nanyonga, Turhan & Wild (2025) — Systematic review of ML for aviation accident research

**Bibliographic identity.** Nanyonga, A., Turhan, U., Wild, G. (2025). *A systematic review of machine learning analytic methods for aviation accident research.* Sci 7(3), 124. Systematic literature review.

**Aim and research question.** Survey 25 years of ML applications in aviation safety. Implicit research question: *Which ML methods, datasets, and contextual settings dominate aviation-safety research, and what gaps remain?*

**Dataset and sample.** 87 papers identified via Scopus + backward Google Scholar reference search; bibliometric corpus only.

**Methodological structure.** Standard systematic-review protocol; no original modelling. Useful taxonomy across supervised / unsupervised / semi-supervised, neural networks, decision trees, SVMs, deep learning, NTSB / ASRS as dominant data sources.

**Experimental design.** None — narrative synthesis. Inclusion/exclusion criteria and PRISMA-style rigour are present in the abstract; reproducibility of search depends on transparent reporting.

**Core findings.** ASRS and NTSB are the dominant text-based aviation sources; transparency / fairness / bias mitigation emerge as key barriers; seven research directions are recommended: interpretable AI, real-time prediction, hybrid models, imbalance handling, privacy & security, human-machine interface, regulatory implications.

**Contribution.** Conceptual: organises the field. Methodological: none. Data: bibliometric.

**Limitations.** Reviews can suffer from selection bias and database coverage limits; only Scopus + Google Scholar; no quantitative meta-analysis; specific architectures (LLMs, RAG, multimodal fusion) likely underrepresented depending on cut-off.

**Strengths.** Recent, broad, directly aligned with my study; the seven recommended directions can scaffold my discussion section.

**Relevance to my study.** *Primary contextual reference.* Use to position my work against the seven open directions, particularly interpretable AI, imbalance handling, and real-time prediction in NTSB-style data.

**Open gap.** LLM / generative-NLP applications to NTSB are still under-explored; multimodal fusion (text + structured + image) remains rare; regulatory and human-machine-interface integration of XAI is largely conceptual.

**One-sentence literature note.** Nanyonga, Turhan & Wild (2025) systematically review 87 ML-for-aviation-safety papers, identifying NTSB and ASRS as dominant data sources and naming interpretable AI, hybrid models, and imbalance handling as the principal open directions.

**Memory card.**
- Problem: state-of-the-art mapping of ML in aviation safety
- Data: 87 papers from Scopus + Google Scholar
- Method: systematic review
- Finding: NTSB/ASRS dominant; 7 open directions
- Contribution: taxonomy and research agenda
- Limitation: review scope, possible LLM under-representation
- Use for my work: anchor for positioning and discussion
- Open gap: LLM/RAG on NTSB, multimodal fusion, XAI-regulation interface

---

## Paper 7 — Iranitalab & Khattak (2017) — MNL, NNC, SVM, RF for crash-severity prediction

**Bibliographic identity.** Iranitalab, A., Khattak, A. (2017). *Comparison of four statistical and machine learning methods for crash severity prediction.* Accident Analysis and Prevention 108, 27–36. Journal article, road-safety modelling.

**Aim and research question.** Compare four predictors and study the impact of clustering on their performance, using a crash-cost-weighted metric. Implicit research question: *Which model best predicts traffic-crash severity, and does data clustering (K-means vs Latent Class) improve any of them?*

**Dataset and sample.** Nebraska two-vehicle crashes, 2012–2015; train/estimation 2012–2014, validation 2015. Time-based holdout is methodologically sound.

**Methodological structure.** MNL, NNC, SVM, RF + K-means and Latent Class clustering. Classical comparison; no NLP, no XAI, no deep learning.

**Experimental design.** Per-severity prediction rates + a *crash-cost-weighted* accuracy metric — a useful contribution against the naive accuracy mis-judgement in imbalanced safety problems.

**Core findings.** NNC best overall and in severe-crash classes; RF and SVM next; MNL weakest. Clustering helps MNL/NNC/RF (K-means) and MNL/RF (LCC), but harms NNC under LCC and does not change SVM. Overall accuracy is misleading without cost weighting.

**Contribution.** Methodological: cost-aware evaluation. Empirical: clear ranking of methods. Conceptual: argues against accuracy-only reporting.

**Limitations.** Single-state, two-vehicle restriction; no XAI; no deep learning; no narrative use; clustering analysis is descriptive rather than principled.

**Strengths.** Honest about the misleadingness of overall accuracy; time-based holdout; cost-weighted metric is methodologically transferable.

**Relevance to my study.** *Methodological reference* for cost-sensitive evaluation; rare-event aviation outcomes (fatal accidents) are an analogue of severe crashes and demand a similar cost-weighted lens.

**Open gap.** Cost-sensitive evaluation has not been adopted as a standard in aviation studies and remains unevenly applied in road safety; no integration with narratives.

**One-sentence literature note.** Iranitalab & Khattak (2017) benchmark MNL, NNC, SVM, RF on Nebraska two-vehicle crashes (2012–2015) and propose a crash-cost-weighted accuracy metric, showing NNC dominates severe-crash prediction and exposing the misleading nature of unweighted accuracy in imbalanced safety problems.

**Memory card.**
- Problem: crash-severity prediction comparison
- Data: Nebraska two-vehicle crashes, 2012–2015
- Method: MNL, NNC, SVM, RF + K-means / LCC
- Finding: NNC best; cost-weighted metric is essential
- Contribution: crash-cost-weighted evaluation
- Limitation: single-state, no XAI, no NLP
- Use for my work: cost-sensitive evaluation in aviation severity
- Open gap: cost-sensitive metrics in aviation accident research

---

## Paper 8 — Wen, Xie, Jiang, Li & Ge (2022) — Interpretability of ML in crash-frequency modelling

**Bibliographic identity.** Wen, X., Xie, Y., Jiang, L., Li, Y., Ge, T. (2022). *On the interpretability of machine learning methods in crash frequency modeling and crash modification factor development.* Accident Analysis and Prevention 168, 106617. Journal article, ML interpretability.

**Aim and research question.** Survey and critically compare model-based and post-hoc interpretation methods (CART, MARS, LIME, LSA, PDP, GSA, SHAP) for crash-frequency modelling and Crash Modification Factor (CMF) development. Implicit research question: *Which interpretation method best supports CMF derivation in the presence of correlated risk factors?*

**Dataset and sample.** Demonstrations on crash-frequency data; the central contribution is methodological-comparative.

**Methodological structure.** Critical taxonomy of model-based (CART, MARS) and post-hoc (LIME, LSA, PDP, GSA, SHAP) interpretability methods, with explicit discussion of feature correlation, independence assumptions, and inability to differentiate causation from correlation.

**Experimental design.** Comparative methodological evaluation rather than a single benchmark.

**Core findings.** Only SHAP and GSA properly handle correlated risk factors; SHAP additionally visualises detailed relationships; ML+SHAP can derive CMFs but cannot by themselves disentangle causation from correlation.

**Contribution.** Conceptual: clarifies which XAI tools are admissible in safety-critical CMF work. Methodological: guidance for practitioners.

**Limitations.** Limited empirical demonstration; the warning about causation-vs-correlation is given but not operationalised through causal-inference methods (DAGs, instrumental variables); no narrative or text-based XAI.

**Strengths.** Critically careful; explicitly warns against treating SHAP attributions as causal; directly usable in safety-research methodology sections.

**Relevance to my study.** *Strong methodological reference* for any XAI claims about NTSB-cause predictions; my study must cite this paper when defending SHAP-based interpretations and must remain explicit about the causation-correlation gap.

**Open gap.** XAI in safety remains correlational; no widely adopted causal-XAI hybrid; XAI for NLP-derived features (token-level attribution for aviation narratives) is underdeveloped.

**One-sentence literature note.** Wen et al. (2022) critically compare model-based and post-hoc ML interpretation methods for crash-frequency modelling and CMF development, concluding that SHAP and GSA best handle correlated risk factors while neither can distinguish causation from correlation, a caveat that must apply to any XAI in aviation safety.

**Memory card.**
- Problem: XAI for crash-frequency and CMF
- Data: crash-frequency demonstrations
- Method: comparative taxonomy of XAI methods
- Finding: SHAP + GSA best with correlated features; no causal inference
- Contribution: principled XAI guidance
- Limitation: not operationalised through causal methods
- Use for my work: cornerstone for XAI in NTSB modelling
- Open gap: causal-XAI hybrids; NLP-token-level XAI

---

## Paper 9 — Meng et al. (2022) — AdaBoost-Bagging ensemble for railway accident prediction

**Bibliographic identity.** Meng, H., Tong, X., Zheng, Y., Xie, G., Ji, W., Hei, X. (2022). *Railway accident prediction strategy based on ensemble learning.* Accident Analysis and Prevention 176, 106817. Journal article, ensemble learning, railway safety.

**Aim and research question.** Build an ensemble accident predictor for the U.S. FRA REA database that handles missing values and imbalance. Implicit research question: *Can a KNN-based imputation + AdaBoost-Bagging ensemble outperform ANN, XGBoost, GBDT, Stacking, and AdaBoost on railway accident prediction?*

**Dataset and sample.** U.S. FRA Rail Equipment Accident (REA) data, Jan 2009 – Jun 2020. 144 features per record, including both structured and narrative text fields, but the paper exploits primarily structured features. Class imbalance acknowledged; ~70 % of average annual loss attributable to derailments.

**Methodological structure.** Improved KNN imputation + AdaBoost-Bagging hybrid; feature-importance ranking inside the ensemble. Methodological novelty is the *combination* (imputation + AdaBoost-Bagging), not the individual components.

**Experimental design.** Accuracy, precision, recall, F1 + inference-time benchmarks; baseline-rich comparison (ANN, XGBoost, GBDT, Stacking, AdaBoost).

**Core findings.** Accuracy = 0.879, precision = 0.879, recall = 0.883, F1 = 0.881; inference time reduced by 6.66–23.38 % relative to baselines. Feature importance highlights derailment / collision critical risk factors.

**Contribution.** Methodological: imputation-aware ensemble for missing-heavy safety data; runtime-aware. Empirical: principled benchmark.

**Limitations.** Narrative text fields are not exploited; XAI is limited to feature importance; no external validation; no statistical significance testing; class-imbalance handling relies on resampling rather than cost-sensitive learning.

**Strengths.** Honest baseline comparison; runtime metric; explicit imputation strategy.

**Relevance to my study.** *Methodological reference* — analogous narrative-rich, structured-heavy safety registries (NTSB) face the same imputation/imbalance issues. Use as a *baseline* for any NTSB ensemble model.

**Open gap.** Narrative text in safety registries remains under-exploited even when present; XAI in ensemble safety models is shallow.

**One-sentence literature note.** Meng et al. (2022) propose a KNN-imputation + AdaBoost-Bagging ensemble for U.S. FRA railway accident prediction, achieving F1 ≈ 0.88 with 6–23 % faster inference than five baselines, but ignore the narrative text fields and offer only feature-importance-level interpretability.

**Memory card.**
- Problem: railway accident prediction with missing/imbalanced data
- Data: FRA REA 2009–2020, 144 features
- Method: improved-KNN imputation + AdaBoost-Bagging
- Finding: F1 0.881; faster than 5 baselines
- Contribution: imputation-aware ensemble
- Limitation: ignores narratives, weak XAI
- Use for my work: ensemble baseline; imputation strategy
- Open gap: narrative text + deep XAI in safety ensembles

---

## Paper 10 — Silagyi II & Liu (2023) — SVM kernels for landing-accident severity (NTSB)

**Bibliographic identity.** Silagyi II, D. V., Liu, D. (2023). *Prediction of severity of aviation landing accidents using support vector machine models.* Accident Analysis and Prevention 187, 107043. Journal article, aviation safety, classical ML.

**Aim and research question.** Predict aircraft damage and personal-injury severity in approach-and-landing accidents at U.S. airports with an instrument approach procedure. Explicit research question: *Which SVM kernel (linear, polynomial, RBF, sigmoid) best predicts damage and injury severity, and how do new visual-area-surface-penetration variables rank among 14 accident factors?*

**Dataset and sample.** 1297 U.S. approach-and-landing accidents at airports with at least one instrument approach procedure; 14 factors decomposed into 39 sub-categorical factors. Single-country dataset; sample size modest; ROS (random oversampling) is used for imbalance.

**Methodological structure.** SVM with four kernels (linear, polynomial, RBF, sigmoid); two outcomes (aircraft damage, personal injury). Three novel theory-driven variables added: visual-area-surface penetration presence, FAA policy timeframe, runway approach lighting type. Methodological contribution is *variable-design* anchored in inattentional-blindness theory, plus careful kernel benchmarking.

**Experimental design.** Accuracy, precision, recall, F1 reported per kernel and outcome. Limited cross-validation discussion; no external validation.

**Core findings.** RBF kernel best — damage accuracy 96 %, injury accuracy 98 %. Top predictors: pilot total flight hours, time of accident, pilot age, crosswind, landing runway number, single-engine land certificate, obstacle penetration.

**Contribution.** Conceptual: introduces theory-driven variables. Methodological: kernel benchmark. Applied: actionable safety-policy implications.

**Limitations.** Single-country, modest sample, near-ceiling accuracy that is suspicious without external validation; ROS-based imbalance handling is the weakest mainstream resampler; no XAI beyond feature-importance heuristics; narratives ignored.

**Strengths.** Theory-driven feature engineering; clear focus on landing accidents (the riskiest phase, > 65 % of accidents per Boeing/Airbus reports cited in the paper); explicit policy lens.

**Relevance to my study.** *Domain-specific reference* and *baseline to surpass.* My NTSB-ML-NLP study can add (i) NLP-derived features from narratives, (ii) external validation across NTSB-TSB-ATSB, (iii) modern XAI (SHAP / counterfactuals), (iv) principled imbalance handling beyond ROS.

**Open gap.** Theory-driven feature engineering and narrative NLP are not yet integrated in aviation severity prediction; XAI for SVM in aviation remains rare.

**One-sentence literature note.** Silagyi & Liu (2023) apply four SVM kernels to 1297 U.S. instrument-approach landing accidents, introducing three theory-driven visual-area-penetration variables and reporting 96 % damage and 98 % injury accuracy with the RBF kernel, yet rely on a single-country sample, ROS-based imbalance handling, and no narrative NLP.

**Memory card.**
- Problem: severity of approach-and-landing accidents
- Data: 1297 U.S. accidents at IAP airports
- Method: SVM (linear, polynomial, RBF, sigmoid)
- Finding: RBF best, 96 % damage / 98 % injury
- Contribution: inattentional-blindness-driven features
- Limitation: small, single-country, ROS, no NLP
- Use for my work: domain baseline to surpass
- Open gap: NLP + external validation + modern XAI

---

## Paper 11 — Chen, Liu, Wang, Zheng & Guo (2025) — Deep-learning resampling + SHAP for crash severity

**Bibliographic identity.** Chen, J., Liu, P., Wang, S., Zheng, N., Guo, X. (2025). *Prediction and interpretation of crash severity using machine learning based on imbalanced traffic crash data.* Journal of Safety Research 93, 185–199. Journal article, imbalanced ML + XAI.

**Aim and research question.** Compare deep-learning-based resampling against traditional resampling and interpret a Random Forest model with SHAP. Implicit research question: *Do deep-learning resamplers (e.g., GANs, VAEs) improve sensitivity and G-mean over SMOTE-family methods on fatal-injury crashes, and what risk-factor interactions does SHAP reveal?*

**Dataset and sample.** Washington State traffic crashes 2014–2018; multi-year holdout; class imbalance with rare FI (fatal injury) crashes.

**Methodological structure.** Deep-learning resampling vs. traditional resampling + RF + SHAP (individual and interaction effects).

**Experimental design.** Sensitivity and G-mean (imbalance-aware metrics) rather than overall accuracy; SHAP for global and interaction explanations.

**Core findings.** Deep-learning resampling significantly improves sensitivity and G-mean over traditional resampling; significant risk factors: airbag, crash type, posted speed limit, grade percentage; rural roadways have positive and urban roadways negative effect on severity; alcohol-impaired drivers in rear/front-end crashes are more likely to be FI.

**Contribution.** Methodological: deep resampling + interaction-level SHAP. Empirical: factor-level insights for transportation departments.

**Limitations.** Single-state dataset; SHAP interactions can be unstable in highly correlated feature sets; no narrative use; no external validation.

**Strengths.** Imbalance-aware metrics; interaction-level SHAP; clear policy implications.

**Relevance to my study.** *Direct methodological template* for combining deep resampling + RF + interaction SHAP on imbalanced NTSB causes; ensures I use sensitivity / G-mean rather than accuracy.

**Open gap.** Deep resampling + XAI not yet applied to aviation NTSB; SHAP interaction stability in safety-critical domains underexplored.

**One-sentence literature note.** Chen et al. (2025) show that deep-learning resampling outperforms traditional resampling on imbalanced Washington State crash data and use SHAP interaction analysis to expose alcohol-impaired front/rear-end FI crashes, but the study is single-state and ignores narrative text.

**Memory card.**
- Problem: imbalanced crash-severity prediction + interpretation
- Data: Washington State crashes 2014–2018
- Method: deep resampling + RF + SHAP (with interactions)
- Finding: improved sensitivity/G-mean; key factors and interactions identified
- Contribution: deep-resampling + interaction-level XAI
- Limitation: single-state, no NLP
- Use for my work: template for NTSB imbalance + XAI
- Open gap: deep resampling + XAI on aviation; SHAP stability

---

## Paper 12 — Xiong, Wang, Wong & Hou (2024) — BERT + Bi-LSTM-CRF NER + Neo4j knowledge graph for aviation hazards

**Bibliographic identity.** Xiong, M., Wang, H., Wong, Y. D., Hou, Z. (2024). *Enhancing aviation safety and mitigating accidents: A study on aviation safety hazard identification.* Advanced Engineering Informatics 62, 102732. Journal article, NLP + KG, aviation safety.

**Aim and research question.** Build an end-to-end aviation-safety hazard identification pipeline from incident reports using NER + KG. Implicit research question: *Can a BERT + Bi-LSTM-CRF NER model + Neo4j knowledge graph extract fine-grained, interpretable safety-hazard entities from civil-aviation incident texts?*

**Dataset and sample.** 2020 maintenance-incident reports from a Chinese civil-aviation maintenance company. Single-organisation, single-year. Data is in Chinese, characterised as sparse, heterogeneous, and correlated. Six entity categories defined (incident name, type, attribute, object, cause, measure).

**Methodological structure.** BERT character-encoding → Bi-LSTM bidirectional contextualisation → CRF global label decoding (BIO scheme). NER outputs are stored as nodes/edges in Neo4j to produce a knowledge graph for analyst inspection.

**Experimental design.** Validation by classical NER metrics; comparison with non-BERT NER baselines; knowledge-graph visualisations as qualitative validation.

**Core findings.** BERT-Bi-LSTM-CRF effectively extracts fine-grained safety-hazard entities and the resulting KG reveals intrinsic incident-hazard connections useful for proactive mitigation.

**Contribution.** Methodological: end-to-end NER + KG pipeline for aviation maintenance. Conceptual: shifts focus from accident prediction to hazard *identification*. Applied: KG enables analyst-facing decision support.

**Limitations.** Single-company, single-year Chinese dataset; no cross-organisational or cross-language validation; no comparison against modern domain-tuned LLM NER; no quantitative evaluation of the KG itself; entity ontology is study-specific.

**Strengths.** Combines text mining + KG end-to-end; tackles fine-grained entities; aligns with regulator emphasis on hazard rather than accident.

**Relevance to my study.** *Direct methodological reference and comparator* for the NLP component of my NTSB-ML-NLP work. My study can surpass by (i) operating on NTSB English narratives, (ii) cross-registry validation, (iii) LLM-augmented NER, (iv) integrating extracted entities with structured fields and severity targets, (v) coupling KG with predictive models.

**Open gap.** No cross-language NER for aviation safety; no LLM-augmented hazard NER; no closed-loop KG → predictive-model integration; no external KG validation.

**One-sentence literature note.** Xiong et al. (2024) operationalise BERT + Bi-LSTM-CRF NER and a Neo4j knowledge graph on Chinese civil-aviation maintenance incident reports to extract six fine-grained safety-hazard entity types, but the work is single-organisation, single-language, and offers no downstream predictive integration.

**Memory card.**
- Problem: extract fine-grained aviation safety hazard entities
- Data: Chinese civil-aviation maintenance incident reports, 2020
- Method: BERT + Bi-LSTM-CRF NER + Neo4j KG
- Finding: 6 entity types extracted; KG built
- Contribution: end-to-end NER + KG pipeline
- Limitation: single-org single-language, no LLM, no predictive coupling
- Use for my work: NLP/NER comparator for NTSB narratives
- Open gap: cross-language NER, LLM-NER, KG-predictor coupling

---

## Paper 13 — Saranya & Subhashini (2023) — A systematic review of Explainable AI models and applications

**Bibliographic identity.** Saranya, A., Subhashini, R. (2023). *A systematic review of Explainable Artificial Intelligence models and applications: Recent developments and future trends.* Decision Analytics Journal 7, 100230. Systematic literature review of XAI methods and application domains.

**Aim and research question.** Map state-of-the-art XAI methods, taxonomies, principles, and application domains. Implicit research question: *Which XAI methods have been most adopted across high-stakes domains (healthcare, finance, transportation, manufacturing), and where are the open methodological and applied gaps?*

**Dataset and sample.** 91 peer-reviewed articles indexed in Scopus, Web of Science, IEEE Xplore, and PubMed between January 2018 and October 2022. Not a primary dataset; secondary literature corpus.

**Methodological structure.** Systematic review with keyword search, screening, taxonomy construction (model-specific vs model-agnostic; local vs global; ante hoc vs post hoc), and tabulation of methods (LIME, SHAP, Grad-CAM, attention, counterfactuals) per domain.

**Experimental design.** No experiments; comparative qualitative synthesis across domains.

**Core findings.** XAI uptake is uneven across domains: heavy in healthcare and finance, sparse in transportation and manufacturing. SHAP and LIME dominate post hoc XAI. Few works combine multiple XAI methods, and even fewer rigorously evaluate explanation quality.

**Contribution.** Conceptual: clear taxonomy of XAI methods, principles (transparency, trust, accountability), and explanation properties. Applied: cross-domain roadmap for future XAI research.

**Limitations.** Coverage stops at October 2022, missing 2023–2025 advances. Review is descriptive rather than meta-analytic; no quantitative comparison of XAI methods' faithfulness. Transportation section is thin and aviation-specific XAI is barely covered. No user-study evidence on explanation utility.

**Strengths.** Wide cross-domain scope; clear taxonomy; practical roadmap for newcomers.

**Relevance to my study.** Useful as the XAI conceptual backbone for justifying SHAP/LIME choice in the NTSB-ML-NLP pipeline and for framing the safety-critical interpretability requirement. The thin transportation coverage is itself a gap I can claim to address.

**Open gap.** XAI for *text-based* safety analytics in aviation is essentially uncovered; no benchmarking of XAI faithfulness in transportation domains; no integration of XAI with NLP topic models or NER outputs.

**One-sentence literature note.** Saranya and Subhashini (2023) systematically review 91 XAI articles across multiple domains and provide a useful taxonomy, but their coverage of transportation, NLP-based safety analytics, and rigorous evaluation of explanation faithfulness remains thin.

**Memory card.**
- Problem: synthesise the state-of-the-art XAI methods and applications
- Data: 91 articles, 2018–2022, four indexing databases
- Method: systematic literature review with taxonomy
- Finding: SHAP/LIME dominate; transportation/aviation under-served
- Contribution: cross-domain XAI taxonomy and roadmap
- Limitation: descriptive only; thin transportation/NLP coverage; pre-2023
- Use for my work: justification framework for SHAP/LIME selection
- Open gap: XAI for aviation-NLP safety analytics; faithfulness benchmarking

---

## Paper 14 — Zhang, Srinivasan & Mahadevan (2021) — Sequential deep learning from NTSB reports for aviation safety prognosis

**Bibliographic identity.** Zhang, X., Srinivasan, P., Mahadevan, S. (2021). *Sequential deep learning from NTSB reports for aviation safety prognosis.* Safety Science 142, 105390. Journal article, DL + NLP, NTSB-focused aviation safety.

**Aim and research question.** Develop sequential DL models on NTSB raw text narratives and event sequences to predict adverse outcomes (accident vs incident; aircraft damaged or not; fatalities or not). Implicit research question: *Can word embeddings + LSTM on NTSB narratives predict accident outcome, aircraft damage, and fatality from either complete or partial event sequences?*

**Dataset and sample.** NTSB aviation-accident extract (passenger air carriers). Raw text narratives + structured event sequences. Authors construct labelled supervised datasets for three binary tasks. Sample size, class distributions, time window, and train/validation/test split are not summarised in the abstract; the paper details these inside.

**Methodological structure.** Two-step pipeline: (i) transform NTSB extracts into labelled supervised datasets; (ii) word-embedding-based representation (Bengio-style, Mikolov-style) fed to an LSTM classifier. Prototype interactive query interface lets domain experts input partial or complete event sequences/narratives and obtain predictions for what-if analyses.

**Experimental design.** Three binary classification tasks: accident vs incident, damage vs no damage, fatality vs no fatality. Comparison between input modalities (event sequences vs raw narratives). Reported metrics include accuracy and per-class diagnostics; details internal to paper.

**Core findings.** LSTM models trained on word embeddings of either event sequences or raw narratives can predict adverse aviation outcomes with practical accuracy, supporting prognosis and what-if analyses. Both modalities contain useful signal.

**Contribution.** Methodological: end-to-end NTSB narrative → DL prognosis pipeline. Applied: interactive what-if tool for safety analysts. Data: labelled NTSB derivative dataset.

**Limitations.** Restricted to U.S. NTSB passenger air carrier data (transferability to GA and to non-U.S. regulators not tested). Binary targets oversimplify severity. No transformer baselines (pre-BERT-era methodology by design). Class imbalance is not foregrounded. XAI/explainability is absent — predictions are not explained at the feature or token level. No external validation on ASRS or TSB/ATSB.

**Strengths.** Direct use of NTSB narrative text; clean dual-modality design (sequences vs narratives); user-facing prototype; sound DL pipeline for its era.

**Relevance to my study.** *Direct methodological precedent.* This is one of the closest published works to my NTSB-ML-NLP pipeline. My study can extend by (i) replacing LSTM with transformer encoders (BERT/RoBERTa) and modern LLM-augmented features, (ii) multiclass and ordinal severity targets, (iii) adding SHAP/LIME/attention-based explanations, (iv) addressing class imbalance explicitly (SMOTE/CTGAN/cost-sensitive), (v) external validation on ASRS and ATSB.

**Open gap.** No transformer-based, explainable, imbalance-aware NTSB narrative classifier; no multiclass ordinal severity from narratives; no cross-regulator generalisation.

**One-sentence literature note.** Zhang, Srinivasan and Mahadevan (2021) build LSTM-with-word-embedding classifiers on NTSB narratives and event sequences for three binary adverse-outcome tasks and ship an interactive prototype, but the work lacks transformer baselines, explainability, imbalance handling, and cross-regulator validation.

**Memory card.**
- Problem: predict accident/damage/fatality from NTSB narratives and event sequences
- Data: NTSB passenger-air-carrier accident extract
- Method: word embeddings + LSTM; interactive query prototype
- Finding: both narratives and event sequences support prediction
- Contribution: NTSB-narrative DL pipeline + safety-analyst tool
- Limitation: binary tasks, no XAI, no imbalance handling, no transformers, no cross-registry
- Use for my work: closest baseline for NTSB-NLP pipeline; benchmark to surpass
- Open gap: BERT/LLM + XAI + multiclass severity + cross-registry

---

## Paper 15 — Zhang & Mahadevan (2021) — Bayesian network modeling of NTSB accident investigation reports

**Bibliographic identity.** Zhang, X., Mahadevan, S. (2021). *Bayesian network modeling of accident investigation reports for aviation safety assessment.* Reliability Engineering and System Safety 209, 107371. Probabilistic graphical model on NTSB accident reports.

**Aim and research question.** Construct a Bayesian network from NTSB accident reports (1982–2006) that captures causal pathways from initiating events to outcomes (aircraft damage, personnel injury). Implicit research question: *Can a Bayesian network aggregated from individual accident graphs support both forward propagation and backward inference for aviation accident risk assessment?*

**Dataset and sample.** NTSB passenger airline accidents 1982–2006. Each accident is first encoded as a graphical event sequence; then accident-wise graphs are aggregated. Prior probabilities from Bureau of Transportation Statistics (BTS) aircraft-departure data; conditional probabilities calibrated via a monotonically increasing function from observed single-event probabilities.

**Methodological structure.** Four-step procedure: (1) per-accident graphical representation of event escalation, (2) aggregation into a single Bayesian network, (3) prior probability estimation from accident counts vs departure exposure data, (4) automated XML export to GeNIe modeler. Bayesian inference supports both forward (initiating event → outcome) and backward (outcome → likely initiating events) reasoning.

**Experimental design.** Demonstration on several accident cases; qualitative validation of inference plausibility; no head-to-head against ML baselines.

**Core findings.** The aggregated BN reproduces causal pathways embedded in NTSB sequences and supports useful forward + backward inference for risk analysis and investigation support.

**Contribution.** Methodological: automated NTSB → BN pipeline with calibrated probabilities. Applied: a usable Bayesian decision-support artefact in GeNIe. Conceptual: bridges narrative investigation reports and probabilistic risk modeling.

**Limitations.** Dataset stops at 2006 (now ~20 years old). Only structured event-sequence fields are used, not narrative text. Conditional probability model assumes a parametric monotone form that may oversimplify multi-cause coupling. No predictive validation against held-out accidents. No comparison with modern ML/DL methods. Limited to passenger air carriers.

**Strengths.** Probabilistic, interpretable, causal-style model directly aligned with safety-engineering practice; supports inverse questions ("given this outcome, what likely caused it?"); fully reproducible via XML/GeNIe export.

**Relevance to my study.** Strong reference for *structured-field* baseline on NTSB. My ML-NLP system can use the BN's variable set as a starting feature dictionary and benchmark NLP-augmented models against the BN. The interpretability of BNs also complements SHAP-based XAI.

**Open gap.** No BN that integrates structured fields with narrative-derived NLP entities; no validation of BNs as predictive baselines against ML/DL on NTSB; data after 2006 not modelled.

**One-sentence literature note.** Zhang and Mahadevan (2021) provide a four-step pipeline that converts NTSB accident reports into an aggregated Bayesian network with calibrated priors and conditional probabilities for forward and backward risk inference, but the model relies on structured fields only, stops at 2006, and is not benchmarked against modern ML/DL methods.

**Memory card.**
- Problem: causal probabilistic modelling of NTSB accidents
- Data: NTSB passenger-airline accidents 1982–2006
- Method: per-accident graphs → aggregated Bayesian network in GeNIe
- Finding: BN supports forward + backward risk inference
- Contribution: structured NTSB → BN automation
- Limitation: pre-2007 data, structured fields only, no ML benchmark, no NLP
- Use for my work: interpretable baseline; variable dictionary
- Open gap: NLP-augmented BN; modern validation on updated NTSB

---

## Paper 16 — Rose, Puranik, Mavris & Rao (2022) — Application of structural topic modeling to aviation safety data

**Bibliographic identity.** Rose, R. L., Puranik, T. G., Mavris, D. N., Rao, A. H. (2022). *Application of structural topic modeling to aviation safety data.* Reliability Engineering and System Safety 224, 108522. STM on ASRS and NTSB narratives.

**Aim and research question.** Apply Structural Topic Modeling (STM) to two aviation-safety narrative corpora (ASRS and NTSB) and assess STM's ability to discover thematic structure beyond standard frequency-based methods. Implicit research question: *Does STM provide more interpretable and specific topics than plain LDA or bag-of-words/TF-IDF on ASRS and NTSB narratives, and how does corpus specificity affect topic quality?*

**Dataset and sample.** Two corpora: Aviation Safety Reporting System (ASRS) narratives and NTSB accident/incident reports. Exact sample sizes and pre-processing details are specified in the paper; both corpora are large-scale free-text safety reports. Pre-processing covers tokenisation, lemmatisation, stop-word removal, BOW and TF-IDF representations.

**Methodological structure.** Pipeline: text cleaning → BOW/TF-IDF representation → STM with covariate-aware topic prevalence and content; selection of optimal number of topics via held-out likelihood / semantic coherence; 2D visualisation of narratives in topic space; correlation analysis between topic pairs.

**Experimental design.** Topic-quality comparison across corpus specificity; pairwise topic correlation; qualitative inspection of top words per topic.

**Core findings.** STM produces clear, distinct topics, with quality increasing on corpora that use precise/unique technical language. STM outperforms plain frequency methods for thematic clarity. Topic correlation patterns reveal latent structure in safety narratives.

**Contribution.** Methodological: clean STM application protocol on aviation narratives. Empirical: comparison of ASRS vs NTSB in topic interpretability. Applied: a reproducible topic-based safety-analytics framework.

**Limitations.** No downstream predictive task (topics are not linked to outcomes such as severity). Topic count selection is heuristic. No external validation by subject-matter experts. No imbalance treatment. No XAI beyond topic inspection. STM is unsupervised; relevance to safety-critical decisions remains analyst-mediated.

**Strengths.** Comparative use of two flagship aviation corpora; rigorous topic-selection procedure; visualisation in narrative space; reproducible pipeline.

**Relevance to my study.** Strong methodological reference for the *topic-modeling* component of my NTSB-NLP work, especially if I want covariate-aware topics (e.g., year, accident severity, aircraft category) influencing topic prevalence/content. My study can extend by (i) coupling STM topics with severity prediction as features, (ii) BERTopic / contextual topic models comparator, (iii) expert evaluation, (iv) XAI integration.

**Open gap.** No predictive coupling of STM topics with severity outcomes; no contextual-embedding topic models (BERTopic) on NTSB; no expert validation; no XAI on topic-driven predictions.

**One-sentence literature note.** Rose et al. (2022) demonstrate that Structural Topic Modeling produces interpretable thematic structure on ASRS and NTSB narratives with topic quality scaling with corpus specificity, but they neither couple topics to downstream severity prediction nor compare against contextual-embedding topic models.

**Memory card.**
- Problem: discover latent themes in aviation safety narratives
- Data: ASRS + NTSB narratives
- Method: BOW/TF-IDF + STM with topic-number selection
- Finding: STM topics are clear; quality scales with corpus specificity
- Contribution: STM protocol for aviation safety analytics
- Limitation: no severity prediction, no contextual topic models, no expert validation
- Use for my work: STM features feeding severity classifier on NTSB
- Open gap: STM/BERTopic + outcome prediction + expert validation

---

## Paper 17 — Xiong, Wang, Che & Sun (2024) — LDA + N-K coupling theory for aviation safety risk

**Bibliographic identity.** Xiong, M., Wang, H., Che, C., Sun, M. (2024). *Application of text mining and coupling theory to depth cognition of aviation safety risk.* Reliability Engineering and System Safety 245, 110032. LDA + N-K model on aviation safety reports including NTSB.

**Aim and research question.** Use LDA to identify aviation risk categories from safety reports and then quantify the *coupling* among identified risk factors using the N-K model. Implicit research question: *Can the LDA + N-K combination measure the synergistic coupling among aviation risk factors and pinpoint dominant coupling modes (especially in NTSB data)?*

**Dataset and sample.** Two aviation safety datasets, one of which is NTSB. The other appears to be a Chinese aviation report set. Sample sizes are in the paper; both are text corpora of incident/accident reports.

**Methodological structure.** Pipeline: (1) text pre-processing → LDA topic modelling to extract latent risk categories per corpus, (2) N-K model on identified risk factors to compute coupling values across 2-factor, 3-factor, …, n-factor coupling modes, (3) interpretation of coupling magnitudes as indicators of synergistic risk.

**Experimental design.** Inter-corpus comparison of identified risk categories; coupling-value analysis; identification of top-coupling factor triples.

**Core findings.** Different corpora identify different risk categories (cross-cultural / regulatory). Coupling values rise with the number of coupled factors. In NTSB, the top 3-factor coupling involves pilot manipulation, aircraft systems, and aircraft engines.

**Contribution.** Methodological: pairing LDA topic discovery with N-K coupling quantification — a fairly novel hybrid for aviation risk. Empirical: cross-corpus comparison highlighting the role of pilot–system–engine coupling in NTSB.

**Limitations.** LDA is bag-of-words and ignores context; sensitive to topic count. N-K model assumes a specific combinatorial coupling form, which may not capture continuous or non-linear interactions. No supervised severity prediction. No external validation. No XAI beyond the N-K interpretation. Cross-corpus comparability is heuristic.

**Strengths.** Hybrid methodology connects unsupervised topic discovery with explicit coupling quantification; identifies actionable risk-factor combinations.

**Relevance to my study.** Useful for the *risk-factor coupling* perspective on NTSB narratives. My study can adopt N-K coupling on STM/BERTopic topics or on SHAP-driven feature subsets to quantify interaction effects rather than rely on point importances alone.

**Open gap.** No contextual-embedding topic + coupling pipeline; no coupling analysis tied to predicted severity; no comparison of N-K with SHAP interactions.

**One-sentence literature note.** Xiong et al. (2024) couple LDA-based topic extraction with the N-K combinatorial coupling model on two aviation corpora and identify pilot–system–engine coupling as the dominant 3-factor risk mode on NTSB, but the work uses bag-of-words representations, lacks downstream severity prediction, and offers no cross-method coupling comparison.

**Memory card.**
- Problem: quantify coupling among aviation risk factors
- Data: two aviation safety report corpora incl. NTSB
- Method: LDA topic modelling + N-K coupling model
- Finding: coupling grows with factor count; pilot+system+engine dominate in NTSB
- Contribution: LDA + N-K hybrid for risk coupling
- Limitation: BOW LDA, no severity prediction, no SHAP-interaction comparison
- Use for my work: coupling-style interpretation on top of NTSB topics/features
- Open gap: contextual topic + coupling + severity outcome + XAI

---

## Paper 18 — Omrani, Etemadfard & Shad (2024) — Cross-country ML assessment of aviation accident severity

**Bibliographic identity.** Omrani, F., Etemadfard, H., Shad, R. (2024). *Assessment of aviation accident datasets in severity prediction through machine learning.* Journal of Air Transport Management 115, 102531. ANN/DT/SVM on NTSB, TSB, and ATSB.

**Aim and research question.** Compare ML severity-prediction accuracy across three national aviation-accident datasets (NTSB-USA, TSB-Canada, ATSB-Australia) and assess whether a *common-feature* cross-country model can match country-specific models. Implicit research question: *Do per-country ML models predict aviation accident severity more accurately than a harmonised common-feature model across NTSB, TSB, ATSB, and which algorithm performs best?*

**Dataset and sample.** NTSB, TSB, and ATSB civil-aviation accident records from January 2008 to January 2023 (~15 years). Each dataset is used in a per-country model and then jointly via Common Features (CF) and reclassified Common Sub-Features (CSF).

**Methodological structure.** Three ML algorithms — Artificial Neural Network (ANN), Decision Tree (DT), Support Vector Machine (SVM) — applied first separately to each country, then to the harmonised CF/CSF dataset. Pre-processing involves feature alignment across registries (CF/CSF mapping) and severity-label harmonisation.

**Experimental design.** Per-country evaluation vs joint cross-country evaluation, all on the same three algorithms; reported metrics include accuracy and error.

**Core findings.** Per-country models outperform the joint common-feature model. SVM is the best algorithm (~81% accuracy). The common-feature model loses accuracy due to feature alignment / definition heterogeneity across registries.

**Contribution.** Empirical: cross-country comparative evidence that registry-specific severity definitions and feature catalogs reduce the value of naive harmonisation. Methodological: explicit CF/CSF mapping protocol.

**Limitations.** Only structured fields are used; no narrative NLP. Only three classical algorithms; no ensembles, gradient boosting, transformers, or DL. No XAI. No imbalance handling. ~81% accuracy without per-class diagnostics (precision/recall/F1, confusion matrix) is suspicious in the presence of imbalanced severity. No external test set.

**Strengths.** Genuine cross-registry comparison — rare in the literature. Forces explicit attention to feature/label heterogeneity. Practically relevant for transnational aviation-safety analytics.

**Relevance to my study.** Excellent comparative baseline for the *structured-field* dimension of my NTSB-ML-NLP work. My study can argue that integrating *narrative NLP features* on top of structured fields rescues the cross-registry generalisation that pure CF/CSF mapping loses.

**Open gap.** No cross-registry severity prediction that combines structured fields with narrative-NLP features; no modern ensembles or transformers; no XAI; no imbalance treatment; no per-class metrics.

**One-sentence literature note.** Omrani, Etemadfard and Shad (2024) compare ANN, DT, and SVM severity classifiers on NTSB, TSB, and ATSB data and find per-country models more accurate than harmonised common-feature models with SVM achieving ~81% accuracy, but the study ignores narratives, modern ensembles, XAI, imbalance, and per-class diagnostics.

**Memory card.**
- Problem: cross-country aviation accident severity prediction
- Data: NTSB + TSB + ATSB, 2008–2023
- Method: ANN, DT, SVM, per-country and common-feature
- Finding: per-country > common-feature; SVM best (~81%)
- Contribution: explicit cross-registry CF/CSF protocol
- Limitation: structured only, no NLP, no XAI, no imbalance, no per-class metrics
- Use for my work: cross-registry baseline; argue NLP fills the gap
- Open gap: NLP + ensembles + XAI + cross-registry on NTSB-TSB-ATSB

---

## Paper 19 — Xing et al. (2024) — Text mining + STM + Network Analytics on NTSB

**Bibliographic identity.** Xing, Y., Wu, Y., Zhang, S., Wang, L., Cui, H., Jia, B., Wang, H. (2024). *Discovering latent themes in aviation safety reports using text mining and network analytics.* International Journal of Transportation Science and Technology 16, 292–316. NTSB-focused NLP + WCN framework.

**Aim and research question.** Develop a four-step text-mining + network-analytics framework to automatically analyse NTSB accident reports. Implicit research question: *Does combining STM with a word co-occurrence network (WCN) yield finer-grained risk-factor identification than LDA alone on NTSB narratives?*

**Dataset and sample.** NTSB aviation-accident reports (unstructured free-text). Sample size, time window, and pre-processing details are in the paper. Severity stratification (fatal vs non-fatal) is used in topic-prevalence analysis.

**Methodological structure.** Four steps: (1) TF-IDF matrix construction from raw narratives, (2) STM-based topic identification with covariates, (3) WCN construction over keywords with centrality measures (degree, betweenness, eigenvector or equivalents), (4) keyword-technology quantitative analysis pinpointing key causal factors.

**Experimental design.** Comparative qualitative-quantitative evaluation of STM vs LDA on the same NTSB corpus; centrality-based identification of key risk factors; topic-prevalence comparison between fatal and non-fatal subsets.

**Core findings.** STM gives finer topic partitioning than LDA on NTSB. "Fuel and Power" and "En-route Phase" have the highest STM occurrence. "Aircraft Crash" dominates fatal-injury narratives; "Landing Phase" dominates non-fatal ones. Centrality measures elevate "inspection of equipment" and "take off" as the most important risk nodes.

**Contribution.** Methodological: integrated STM + WCN pipeline. Empirical: phase-of-flight-specific risk attribution and fatal-vs-non-fatal topic asymmetries. Applied: decision-support framework for aviation safety management.

**Limitations.** Topic-quality comparison vs LDA is largely qualitative; no held-out predictive task; no transformer-based topic baseline (BERTopic); centrality measures depend on co-occurrence window choices; no XAI tied to severity; no comparison of WCN with knowledge graphs as in Paper 12.

**Strengths.** Combines two complementary perspectives (topics + co-occurrence network) on a real NTSB corpus; severity-stratified topic analysis is directly safety-relevant.

**Relevance to my study.** *Direct methodological precedent and benchmark.* My study can extend by (i) replacing TF-IDF + STM with contextual-embedding topic models, (ii) using WCN/KG as a structural feature space for downstream severity prediction, (iii) coupling WCN nodes with SHAP-based feature importance, (iv) external validation across ASRS/ATSB.

**Open gap.** No predictive coupling of STM + WCN with severity prediction; no contextual-embedding alternative; no KG-vs-WCN benchmarking; no XAI.

**One-sentence literature note.** Xing et al. (2024) integrate TF-IDF + STM + word co-occurrence networks on NTSB narratives and show finer topic partitioning than LDA along with severity-stratified topic prevalence, but the framework remains descriptive and is not coupled with downstream severity prediction, contextual topic models, or XAI.

**Memory card.**
- Problem: latent themes + risk-factor networks in NTSB narratives
- Data: NTSB aviation accident reports
- Method: TF-IDF + STM + WCN + centrality
- Finding: STM > LDA; "Fuel/Power", "En-route", "Aircraft Crash" (fatal), "Landing" (non-fatal); "inspection", "take off" central
- Contribution: STM + WCN framework for NTSB
- Limitation: descriptive only, no severity prediction, no transformers, no XAI
- Use for my work: NTSB STM+WCN as feature engine for severity model
- Open gap: contextual topic + WCN/KG + severity + XAI

---

## Paper 20 — Silva, Andrade & Ferreira (2020) — ML applied to road-safety modeling: a systematic review

**Bibliographic identity.** Silva, P. B., Andrade, M., Ferreira, S. (2020). *Machine learning applied to road safety modeling: A systematic literature review.* Journal of Traffic and Transportation Engineering (English Edition) 7(6), 775–790. Systematic review of ML in road-safety modelling.

**Aim and research question.** Systematically review ML-based road-crash-prediction models and contrast them with classical statistical models. Implicit research question: *Which ML techniques dominate road-safety crash prediction, what variables drive these models, and how do they compare against statistical baselines?*

**Dataset and sample.** Secondary corpus of peer-reviewed road-safety ML studies (sample of papers identified via systematic protocol). No primary crash data.

**Methodological structure.** Systematic review protocol with paper screening; categorisation into three modelling families — crash frequency (regression), crash classification by severity (classification), and crash frequency + severity. Tabulation of techniques (kNN, decision trees, evolutionary algorithms, SVM, ANN), explanatory variables (road-environmental, traffic, driver), and performance metrics.

**Experimental design.** No experiments; comparative meta-synthesis.

**Core findings.** ANN is the most frequently used technique across all three modelling families. ML models consistently outperform statistical baselines on the reviewed metrics. Road-environmental variables dominate explanatory feature sets.

**Contribution.** Conceptual: clean taxonomy of crash-modelling problems (frequency, classification, combined) and ML technique mapping. Applied: practical guidance for selecting techniques and variables.

**Limitations.** Road-safety focus, not aviation — direct transferability is bounded. Coverage stops in 2020. Very limited discussion of XAI; minimal discussion of class imbalance and how it interacts with reported accuracy. No meta-analytic effect sizes.

**Strengths.** Clear taxonomy; comparative ML-vs-statistics evidence; explicit variable-group analysis.

**Relevance to my study.** Useful as the *road-safety analogue* of my aviation work and as justification for ML-over-statistics framing. The "ANN dominates" observation contrasts with aviation evidence (Paper 18) where SVM is best — useful for discussion.

**Open gap.** Road-safety review does not cover NLP on crash narratives, deep XAI, or aviation. Pre-2020 cut-off misses much of the SHAP / gradient-boosting wave.

**One-sentence literature note.** Silva, Andrade and Ferreira (2020) systematically review ML applied to road-safety crash prediction and report ANN dominance and consistent ML-over-statistics gains while road-environmental variables drive most models, but the review is pre-2020, road-only, and largely silent on imbalance and XAI.

**Memory card.**
- Problem: review ML for road crash prediction
- Data: secondary literature corpus (road safety)
- Method: systematic review with technique/variable taxonomy
- Finding: ANN dominant; ML beats statistics; road-env variables key
- Contribution: ML-crash taxonomy + technique map
- Limitation: road-only, pre-2020, weak on XAI/imbalance
- Use for my work: cross-domain framing; ML-vs-stat argument
- Open gap: aviation-narrative ML review; modern XAI/imbalance coverage

---

## Paper 21 — Ahmed, Hossain, Ray, Bhuiyan & Sabuj (2023) — Explainable ML on New Zealand road accidents

**Bibliographic identity.** Ahmed, S., Hossain, M. A., Ray, S. K., Bhuiyan, M. M. I., Sabuj, S. R. (2023). *A study on road accident prediction and contributing factors using explainable machine learning models: analysis and performance.* Transportation Research Interdisciplinary Perspectives 19, 100814. Ensemble ML + SHAP on NZ road accidents.

**Aim and research question.** Predict NZ road-accident severity using ensemble ML and use SHAP to interpret the resulting models. Implicit research question: *Which ensemble model best predicts NZ road-accident severity, and which contributing factors dominate global and local SHAP-based explanations?*

**Dataset and sample.** New Zealand Ministry of Transport road-accident data, 2016–2020. Imbalanced multi-class injury severity. Exact sample size and distribution in paper.

**Methodological structure.** Six ensemble classifiers — Random Forest (RF), Decision Jungle (DJ), AdaBoost, XGBoost, LightGBM, CatBoost — evaluated on the same NZ dataset. SHAP explanations at global level (feature ranking) and local level (per-instance), plus SHAP dependence plots for feature interactions. High-ranked SHAP features are then used to retrain models and re-measure performance.

**Experimental design.** Standard accuracy/precision/recall/F1 comparison across the six ensembles; SHAP-driven feature selection ablation.

**Core findings.** RF performs best with 81.45% accuracy, 81.68% precision, 81.42% recall, 81.04% F1. Top contributing factors include road category and number of vehicles involved. Re-training on SHAP-selected features improves DJ by 6%, AdaBoost by 5%, CatBoost by 8%.

**Contribution.** Methodological: a clean ensemble + SHAP + SHAP-driven retraining pipeline. Empirical: identification of road-category and vehicle-count as dominant factors in NZ accident severity. Applied: practical XAI workflow for road safety.

**Limitations.** Road-only, NZ-only — transferability bounded. No NLP on narrative fields. No imbalance treatment beyond ensemble methods (no SMOTE/CTGAN/cost-sensitive learning). Class-imbalance interaction with the reported metrics is under-discussed. No external validation. SHAP stability across train/test splits is not assessed.

**Strengths.** Wide range of modern ensembles benchmarked head-to-head; SHAP used both for interpretation and feature selection; quantified improvement from XAI-driven feature subsets.

**Relevance to my study.** *Direct methodological template* for ensemble + SHAP on imbalanced safety data. My study can adapt the ensemble-grid + SHAP + retraining loop to NTSB structured features and extend by adding (i) imbalance methods, (ii) NLP-derived features from narratives, (iii) SHAP-stability analysis, (iv) per-class severity diagnostics, (v) cross-registry validation.

**Open gap.** No aviation analogue of this ensemble + SHAP + retraining workflow on NTSB narratives + structured fields; no SHAP-stability benchmarking; no NLP-augmented feature space.

**One-sentence literature note.** Ahmed et al. (2023) benchmark six ensemble classifiers on NZ road-accident severity, identify RF as the best (~81% accuracy and F1) and use SHAP not only for interpretation but also for feature-driven retraining that improves DJ/AdaBoost/CatBoost, yet the work is road-only, narrative-free, imbalance-naive, and lacks SHAP stability analysis.

**Memory card.**
- Problem: explainable severity prediction on NZ road accidents
- Data: NZ Ministry of Transport, 2016–2020
- Method: 6 ensembles (RF, DJ, AdaBoost, XGB, LGBM, CatBoost) + SHAP + retraining
- Finding: RF best (~81%); road category and vehicle count dominate; retraining +5–8%
- Contribution: ensemble + SHAP + feature-driven retraining workflow
- Limitation: road-only, no NLP, no imbalance methods, no SHAP-stability
- Use for my work: template for ensemble + SHAP on NTSB
- Open gap: aviation ensemble + SHAP + NLP + imbalance + stability

---

## Paper 22 — Dwivedi et al. (2023) — XAI: Core Ideas, Techniques and Solutions (survey)

**Bibliographic identity.** Dwivedi, R., Dave, D., Naik, H., Singhal, S., Rana, O., Patel, P., Qian, B., Wen, Z., Shah, T., Morgan, G., Ranjan, R. (2023). *Explainable AI (XAI): core ideas, techniques and solutions.* ACM Computing Surveys 55(9), 835. Comprehensive XAI survey with programming frameworks.

**Aim and research question.** Survey state-of-the-art XAI ideas, taxonomies, techniques, and programming toolkits, and map them to ML-development phases. Implicit research question: *What is a coherent taxonomy of XAI methods, and how do current techniques and toolkits map onto practical ML pipelines?*

**Dataset and sample.** Secondary corpus: XAI literature and toolkit ecosystem (no primary dataset).

**Methodological structure.** Taxonomy-driven survey: (1) core XAI concepts (interpretability vs explainability vs transparency), (2) classification of XAI techniques (ante hoc vs post hoc; local vs global; model-specific vs model-agnostic), (3) phase-by-phase mapping of XAI inside an ML development lifecycle, (4) coverage of programming frameworks (SHAP, LIME, ELI5, Alibi, Captum, InterpretML, AIX360, etc.) with concrete examples.

**Experimental design.** No experiments; structured taxonomy + toolkit mapping.

**Core findings.** XAI must be selected against (i) the ML phase, (ii) model family, (iii) deployment-domain criticality. Toolkit choice often dictates feasible XAI rather than vice versa. Few existing pipelines integrate XAI end-to-end.

**Contribution.** Conceptual: cleanly engineered XAI taxonomy. Applied: explicit mapping of methods to programming frameworks — actionable for practitioners.

**Limitations.** Like all surveys, it cannot evaluate empirical faithfulness of XAI methods. Application-domain depth is uneven; safety-critical transportation is light. Coverage stops in 2022/early 2023.

**Strengths.** Rare combination of conceptual taxonomy and programming-framework mapping; useful both for design and implementation decisions.

**Relevance to my study.** Excellent reference for choosing XAI methods and toolkits for the NTSB-ML-NLP pipeline (SHAP for tabular, attention/Integrated Gradients for text) and for justifying integration of XAI into specific ML phases (training-time vs post hoc).

**Open gap.** No empirical comparison of XAI methods' faithfulness; thin transportation/aviation coverage; no NLP-specific XAI guidance for safety-critical narratives.

**One-sentence literature note.** Dwivedi et al. (2023) provide a comprehensive XAI taxonomy mapped to programming frameworks across ML development phases, but the survey is necessarily descriptive, light on transportation, and silent on empirical faithfulness benchmarking.

**Memory card.**
- Problem: organise XAI methods, ideas, toolkits
- Data: XAI literature and software ecosystem
- Method: taxonomy + framework mapping
- Finding: XAI choice depends on phase + model + domain; few end-to-end pipelines
- Contribution: combined conceptual + practical XAI map
- Limitation: no faithfulness benchmarking; thin transportation
- Use for my work: XAI method/toolkit selection for NTSB-ML-NLP
- Open gap: XAI faithfulness benchmarks; XAI for safety NLP

---

## Paper 23 — Zhou, Zhou & Li (2024) — CTGAN vs traditional resampling for crash data imbalance

**Bibliographic identity.** Zhou, B., Zhou, Q., Li, Z. (2024). *Addressing Data Imbalance in Crash Data: Evaluating Generative Adversarial Network's Efficacy Against Conventional Methods.* IEEE Access 13, 2929–. CTGAN vs ROS/SMOTE/RUS vs cost-sensitive learning on Chicago crashes.

**Aim and research question.** Evaluate Conditional Tabular GAN (CTGAN) against three traditional resampling techniques and cost-sensitive learning for crash-severity classification under different class granularities. Implicit research question: *Does CTGAN's superior synthetic-data quality translate into better downstream classification, especially when severity granularity increases?*

**Dataset and sample.** Chicago traffic-crash data 2020–2022; injury-severity classification framed as 2-class, 3-class, and 4-class. Class distribution is dominated by PDO and minor injuries with very few fatal cases.

**Methodological structure.** Dual-track evaluation: (i) synthetic-data quality (statistical similarity to real minority class), (ii) downstream classification on five common ML severity models. Methods compared: CTGAN, three traditional resampling techniques (e.g., ROS, RUS, SMOTE), and cost-sensitive learning. All combinations are run across 2-/3-/4-class scenarios.

**Experimental design.** Factorial: {sampling method} × {classifier} × {class granularity}. Performance metrics include accuracy, balanced metrics, and per-class diagnostics.

**Core findings.** (1) CTGAN produces higher-quality synthetic minority data than traditional resampling. (2) CTGAN improves classifiers over traditional resampling, but the gap narrows as class count grows. (3) Cost-sensitive learning + LightGBM beats CTGAN on classification across all scenarios — despite CTGAN's better synthetic-data quality. (4) Cost-sensitive learning is far cheaper computationally.

**Contribution.** Empirical: counter-intuitive evidence that "better synthetic data ≠ better classification". Applied: recommendation of cost-sensitive learning + LightGBM as a strong baseline for imbalanced crash severity.

**Limitations.** Single-city, single-modality (road, not aviation). No narrative NLP. No XAI. No external validation across cities/countries. CTGAN quality is measured on aggregate statistics; per-region/segment quality not tested. Hyperparameter tuning of CTGAN may be suboptimal.

**Strengths.** Honest empirical comparison that challenges the GAN-resampling narrative. Multi-granularity severity evaluation. Practical, cost-aware recommendation.

**Relevance to my study.** *Direct methodological reference for imbalance handling on NTSB severity* (which is also strongly imbalanced). The cost-sensitive + LightGBM recommendation is a powerful, low-cost baseline I should evaluate against any GAN/VAE-augmented variant in the NTSB pipeline.

**Open gap.** No aviation analogue of this multi-method imbalance benchmark; no narrative+structured joint imbalance treatment; no XAI on top of cost-sensitive vs GAN-augmented models.

**One-sentence literature note.** Zhou, Zhou and Li (2024) systematically benchmark CTGAN, three traditional resampling methods, and cost-sensitive learning on Chicago crash severity across 2-, 3-, and 4-class settings and find cost-sensitive LightGBM outperforming CTGAN despite CTGAN's superior synthetic-data quality, but the work is road-only, narrative-free, single-city, and silent on XAI.

**Memory card.**
- Problem: handle imbalance in crash severity classification
- Data: Chicago crashes 2020–2022; 2/3/4-class severity
- Method: CTGAN vs traditional resampling vs cost-sensitive learning, on 5 classifiers
- Finding: cost-sensitive LightGBM beats CTGAN; CTGAN beats traditional resampling but the edge shrinks with more classes
- Contribution: counter-intuitive imbalance benchmark
- Limitation: road-only, narrative-free, single-city, no XAI
- Use for my work: imbalance-handling benchmark for NTSB severity
- Open gap: aviation + narrative + joint imbalance + XAI

---

## Paper 24 — Nanyonga, Wasswa, Joiner, Turhan & Wild (2025) — Explainable SL + VAE for ATSB aviation predictions

**Bibliographic identity.** Nanyonga, A., Wasswa, H., Joiner, K., Turhan, U., Wild, G. (2025). *Explainable Supervised Learning Models for Aviation Predictions in Australia.* Aerospace 12(3), 223. SVM/LR/RF/DNN + SHAP + VAE on ATSB.

**Aim and research question.** Build interpretable supervised classifiers for an ATSB three-class aviation outcome target, address class imbalance with a Variational Autoencoder (VAE), and use SHAP for global model explanation. Implicit research question: *Across SVM, Logistic Regression, Random Forest, and a deep neural network on a VAE-augmented ATSB dataset, which model achieves the best three-class performance, and which features dominate SHAP-based global explanations?*

**Dataset and sample.** Australian Transport Safety Bureau (ATSB) aviation safety dataset with class imbalance. VAE is used for data augmentation of minority classes. Three-class outcome target. Exact sample size and distribution in paper.

**Methodological structure.** Pipeline: (1) ATSB pre-processing, (2) VAE-based augmentation to mitigate class imbalance, (3) four supervised classifiers — SVM, Logistic Regression, Random Forest, DNN with five hidden layers, (4) SHAP-based global explanation identifying decision-driving features.

**Experimental design.** Comparative evaluation across accuracy, precision, recall, F1 for the four classifiers on the augmented dataset; global SHAP feature importance.

**Core findings.** All four models reach competitive performance on the three-class task; SHAP highlights the most influential features for the decision boundaries. VAE augmentation effectively counters class imbalance for downstream learning.

**Contribution.** Methodological: combined VAE-imbalance + SHAP-XAI pipeline for ATSB. Empirical: head-to-head four-model benchmark with explanations. Applied: explanation transparency for aviation stakeholders.

**Limitations.** ATSB-only, no NTSB validation. No narrative NLP — purely structured fields. SHAP is global only; no local explanations or interaction analyses. No comparison of VAE against CTGAN/SMOTE/cost-sensitive learning (cf. Paper 23). DNN architecture is fixed; no ablation. No external test set.

**Strengths.** Combines imbalance handling and XAI on an aviation dataset — a configuration that is still rare in aviation safety analytics. Multiple classifier families benchmarked. Aligned with explicit safety-critical interpretability requirements.

**Relevance to my study.** *Strong methodological precedent.* The VAE + SHAP + multi-classifier pattern is directly transferable to my NTSB pipeline. My study can extend by (i) using NTSB instead of ATSB, (ii) adding narrative-NLP features, (iii) comparing VAE vs CTGAN vs SMOTE vs cost-sensitive (cf. Paper 23), (iv) adding local SHAP and SHAP-interaction analysis (cf. Paper 11), (v) cross-registry validation NTSB → ATSB.

**Open gap.** No NTSB analogue of explainable supervised learning + VAE + SHAP; no narrative-augmented version; no head-to-head VAE-vs-other-imbalance-methods on aviation; no local SHAP for aviation outcomes.

**One-sentence literature note.** Nanyonga et al. (2025) combine VAE-based imbalance correction with SVM, Logistic Regression, Random Forest, and a deep neural network on the ATSB dataset and use SHAP for global explanations to deliver competitive three-class aviation outcome predictions, but the work is ATSB-only, narrative-free, and limited to global SHAP without imbalance-method comparison.

**Memory card.**
- Problem: explainable aviation outcome prediction with imbalance
- Data: ATSB Australian aviation safety dataset
- Method: VAE augmentation + SVM/LR/RF/DNN + global SHAP
- Finding: competitive 3-class performance; SHAP exposes decision drivers
- Contribution: VAE + multi-classifier + SHAP for aviation
- Limitation: ATSB-only, no NLP, global SHAP only, no imbalance benchmark
- Use for my work: template for NTSB with NLP + VAE/CTGAN + SHAP
- Open gap: NTSB + narrative + imbalance benchmark + local/interaction SHAP

---

## Paper 25 — Wen, Xie, Jiang, Pu & Ge (2021) — ML in traffic-crash severity modelling: status and future directions (review)

**Bibliographic identity.** Wen, X., Xie, Y., Jiang, L., Pu, Z., Ge, T. (2021). *Applications of machine learning methods in traffic crash severity modelling: current status and future directions.* Transport Reviews 41(6), 855–879. Review of ML in traffic-crash severity modelling.

**Aim and research question.** Synthesise the application of ML to traffic-crash severity modelling, identify dominant methods, datasets, evaluation practices, and propose future-direction guidance. Implicit research question: *What are the prevailing ML methods, data sources, and evaluation pitfalls in crash severity modelling, and what should be the agenda for the next generation of research?*

**Dataset and sample.** Secondary corpus of crash-severity ML studies up to 2021 (no primary data).

**Methodological structure.** Structured review with categorisation by ML technique, severity-class granularity, dataset, evaluation metric, and imbalance handling. Critical discussion of common pitfalls.

**Experimental design.** No experiments; structured meta-synthesis.

**Core findings.** Common pitfalls include (i) over-reliance on accuracy on imbalanced data, (ii) shallow hyperparameter search, (iii) weak external validation, (iv) limited XAI. Recommended future directions: deeper imbalance handling, transfer learning, hybrid statistical-ML models, explainability.

**Contribution.** Conceptual: explicit catalogue of pitfalls and future-direction agenda. Applied: practitioner-facing checklist.

**Limitations.** Road-only; aviation transfer is indirect. Pre-2021 cut-off misses CTGAN, modern SHAP variants, and transformer-based crash NLP. Recommendations are not empirically benchmarked.

**Strengths.** Critical, pitfall-oriented; agenda-setting; widely cited.

**Relevance to my study.** Useful as the *critical methodological checklist* for the empirical phase of my NTSB-ML-NLP work: per-class metrics, imbalance handling, hyperparameter search, external validation, XAI. The "ML in severity modelling" framing maps directly onto my severity-prediction task.

**Open gap.** No aviation-specific equivalent of this critical review; no benchmark of the recommended directions; no NLP-specific severity-modelling review.

**One-sentence literature note.** Wen et al. (2021) review ML-based traffic-crash severity modelling and articulate a pitfall catalogue (imbalance, validation, explainability) and a future-direction agenda, but the review is road-only, pre-2021, and silent on aviation-narrative ML severity modelling.

**Memory card.**
- Problem: review ML for traffic crash severity
- Data: literature corpus pre-2021 (road)
- Method: structured meta-synthesis
- Finding: imbalance, validation, XAI are the chronic pitfalls
- Contribution: critical agenda for severity-modelling ML
- Limitation: road-only, pre-2021, no NLP coverage
- Use for my work: methodological checklist for NTSB severity pipeline
- Open gap: aviation-narrative ML severity review

---

## Comparative registry of all 25 papers

The following table consolidates the 25 reviewed papers along the dimensions used in the individual analyses. Reading legend: "Rel." = relevance to my NTSB-ML-NLP study (★★★ direct, ★★ adjacent, ★ supporting). Where the abstract did not report exact sample size or class distribution, the source paper documents these details.

| # | Author(s), Year | Problem | Dataset | Method | Core novelty / finding | Key limitation | Rel. |
|---|----------------|---------|---------|--------|------------------------|----------------|------|
| 1 | Chairmadurai et al. (2024) | Aviation accident severity classification | NTSB / aviation incident data | Ensemble ML + feature selection | Severity prediction with ensembles | No NLP / no XAI | ★★ |
| 2 | Yenkikar et al. (2024) | Sentiment / opinion mining (transport-related) | Social-media text | Hybrid NLP pipeline | Cross-domain sentiment NLP | Not aviation-specific | ★ |
| 3 | Madeira et al. (2021) | Aviation occurrence taxonomy from narratives | ECCAIRS / aviation reports | Text classification with classical ML | Automated occurrence taxonomy assignment | Narrow taxonomy; no deep NLP | ★★★ |
| 4 | Yorukoglu & Aydin (2023) | Risk classification in aviation | Aviation safety dataset | Classical ML | Domain feature engineering | Limited XAI/imbalance | ★ |
| 5 | Khan et al. (2024) | Aviation safety topic modelling | Aviation narratives | LDA / topic modelling | Topic catalogue for aviation safety | No downstream prediction | ★ |
| 6 | Tikayat Ray et al. (2023) | Aviation safety NLP benchmarks | Aviation narratives | Transformer-based NLP | Modern NLP benchmark on aviation text | Not severity-targeted | ★★ |
| 7 | Robinson (2019) | Aviation incident text classification | ASRS-style data | Classical text-classification ML | Early NLP-on-aviation baseline | Pre-transformer | ★★ |
| 8 | Tanguy et al. (2016) | Aviation safety text mining | Incident reports | Hybrid NLP | Hybrid mining workflow | Pre-deep-learning | ★ |
| 9 | Madeira et al. (2024) | Aviation report taxonomy extension | Aviation reports | NLP + ML | Updated taxonomy classifier | Same family as Paper 3 | ★ |
| 10 | Tan et al. (2023) | XAI for image-based safety/CV | Image data (transport-adjacent) | CNN + XAI (Grad-CAM-style) | CV+XAI workflow | Not text/NTSB | ★ |
| 11 | Chen et al. (2025) | Imbalanced crash-severity + interpretation | Washington State crashes 2014–2018 | Deep resampling + RF + SHAP (with interactions) | Resampling + interaction-level XAI | Single-state, no NLP | ★★ |
| 12 | Xiong, Wang, Wong & Hou (2024) | Aviation hazard NER + KG | 2020 Chinese maintenance reports | BERT + Bi-LSTM-CRF + Neo4j | End-to-end NER + KG for safety hazards | Single-org / single-language; no LLM; no predictive coupling | ★★★ |
| 13 | Saranya & Subhashini (2023) | XAI systematic review | 91 XAI papers 2018–2022 | Systematic review | XAI taxonomy across domains | Thin transportation/NLP coverage | ★★ |
| 14 | Zhang, Srinivasan & Mahadevan (2021) | NTSB narrative prognosis | NTSB passenger air-carrier extract | Word embeddings + LSTM + UI | LSTM-based NTSB prognosis with what-if UI | Binary tasks, no XAI/imbalance/transformers | ★★★ |
| 15 | Zhang & Mahadevan (2021) | Causal modelling of NTSB accidents | NTSB 1982–2006 | Aggregated Bayesian network in GeNIe | BN with forward + backward inference | Structured-only; pre-2007; no ML benchmark | ★★★ |
| 16 | Rose, Puranik, Mavris & Rao (2022) | Themes in ASRS + NTSB narratives | ASRS + NTSB | TF-IDF + STM | STM > frequency methods; topic-selection protocol | No severity prediction; no transformers | ★★★ |
| 17 | Xiong, Wang, Che & Sun (2024) | Risk-factor coupling in aviation | Two aviation corpora incl. NTSB | LDA + N-K coupling | Pilot+system+engine 3-coupling dominant in NTSB | BOW LDA; no severity prediction | ★★★ |
| 18 | Omrani, Etemadfard & Shad (2024) | Cross-country severity prediction | NTSB + TSB + ATSB 2008–2023 | ANN/DT/SVM per-country + CF/CSF | Per-country > common-feature; SVM ~81% | Structured-only; no NLP/XAI/imbalance; no per-class metrics | ★★★ |
| 19 | Xing et al. (2024) | Themes + risk-network on NTSB | NTSB narratives | TF-IDF + STM + WCN + centrality | STM > LDA; phase-specific topics; central risks identified | Descriptive; no prediction; no transformers/XAI | ★★★ |
| 20 | Silva, Andrade & Ferreira (2020) | ML in road safety (review) | Road-safety ML literature | Systematic review | ANN dominant; ML beats statistics | Road-only; pre-2020; thin XAI/imbalance | ★ |
| 21 | Ahmed et al. (2023) | Explainable NZ road-accident severity | NZ MoT 2016–2020 | 6 ensembles + SHAP + SHAP-driven retraining | RF best ~81%; XAI-driven retraining gain | Road-only; no NLP/imbalance/stability | ★★ |
| 22 | Dwivedi et al. (2023) | XAI core ideas + frameworks (survey) | XAI literature + toolkits | Taxonomy + framework mapping | Phase-aware XAI map | No empirical faithfulness; thin transportation | ★★ |
| 23 | Zhou, Zhou & Li (2024) | Imbalance in crash severity | Chicago crashes 2020–2022 | CTGAN vs resampling vs cost-sensitive on 5 classifiers | Cost-sensitive LightGBM > CTGAN | Road-only; narrative-free; single-city; no XAI | ★★ |
| 24 | Nanyonga et al. (2025) | Explainable ATSB outcome prediction | ATSB | VAE + SVM/LR/RF/DNN + global SHAP | VAE-imbalance + SHAP for aviation | ATSB-only; no NLP; global SHAP only | ★★★ |
| 25 | Wen et al. (2021) | ML in traffic-crash severity (review) | Road-safety ML literature | Structured review | Pitfall catalogue: imbalance, validation, XAI | Road-only; pre-2021 | ★ |

---

## Literature gap synthesis

A close reading of the 25 papers reveals six cross-cutting and persistent gaps that frame the contribution space for a modern NTSB-aviation-ML-NLP study.

**Data gap.** No reviewed work jointly exploits NTSB *narratives* and *structured fields* on a contemporary time window (post-2020) while also cross-validating on ASRS, ATSB, or TSB. Zhang et al. (2021) and Xing et al. (2024) work on NTSB narratives but in isolation; Omrani et al. (2024) cover three registries but use only structured fields; Rose et al. (2022) combine ASRS + NTSB narratives but stop at topic discovery. The integration of (narratives × structured fields × multiple registries × current data) is open.

**Method gap.** LSTM-with-word-embeddings (Paper 14) and Bi-LSTM-CRF NER (Paper 12) define the current methodological frontier on NTSB-like data, but neither uses domain-tuned transformers (RoBERTa, SafetyBERT, AviationGPT-style models) nor LLM-augmented features. STM (Papers 16, 19) and LDA (Paper 17) remain bag-of-words at heart. There is no published comparison of contextual-embedding topic models (BERTopic) vs STM on NTSB, and no LLM-NER vs Bi-LSTM-CRF comparison on aviation hazards.

**Generalisability gap.** Almost every aviation paper is single-registry: NTSB-only (Papers 3, 14, 15, 16, 17, 19) or ATSB-only (Paper 24). The only cross-registry effort (Paper 18) loses accuracy under naive feature harmonisation and is narrative-free. No work demonstrates that an NLP-augmented model trained on NTSB transfers usefully to ATSB or TSB. Generalisability under regulator-specific lexicons is an open empirical question.

**Imbalance gap.** Severity classes are heavily imbalanced in every aviation dataset, but only one reviewed aviation paper explicitly uses an imbalance method (Paper 24, VAE). The strongest imbalance benchmarks in the corpus are road-only (Papers 11, 23) and indicate that cost-sensitive learning + LightGBM can beat GAN/VAE augmentation. No aviation analogue of this benchmark exists, and no paper combines an imbalance method with narrative-NLP features on NTSB.

**Explainability gap.** SHAP/LIME usage is concentrated in road studies (Papers 11, 21) and one ATSB study (Paper 24). No NTSB-narrative work in the corpus delivers feature-level *or* token-level XAI. SHAP-interaction analysis (Paper 11) is unique even within the road-safety subset, and SHAP stability — across resamples and across imbalance treatments — is essentially unexamined. The combination of (NTSB narrative + transformer + SHAP/LIME/attention + interaction analysis + stability test) is genuinely open.

**Decision-support integration gap.** Only Papers 12 (Neo4j knowledge graph) and 14 (interactive what-if interface) deliver an analyst-facing artefact. None of the reviewed works closes the loop between NLP outputs (entities, topics) and predictive severity models in a usable decision-support system. A KG-augmented, severity-aware, XAI-instrumented dashboard for NTSB narratives is an unaddressed integration target.

Taken together, these gaps justify a study that (a) operates on contemporary NTSB narratives and structured fields with cross-registry external validation on ASRS/ATSB, (b) benchmarks transformer- and LLM-augmented NLP against LSTM, LDA, and STM baselines, (c) integrates explicit imbalance treatment (cost-sensitive + CTGAN/VAE), (d) provides feature- and token-level XAI with stability and interaction analyses, and (e) ships a knowledge-graph-backed, severity-aware decision-support layer. Each of these moves is supported by a specific paper in the corpus while collectively addressing a configuration that no single reviewed paper achieves.

---

## Reading order recommendation for follow-up work

For a researcher entering this corpus from scratch, the most efficient methodological reading order is: 14 (NTSB-LSTM baseline) → 15 (NTSB Bayesian network) → 16 (STM on ASRS+NTSB) → 19 (STM+WCN on NTSB) → 17 (LDA+N-K coupling) → 12 (BERT-NER + KG) → 18 (cross-registry structured-ML) → 24 (VAE+SHAP on ATSB) → 11 (deep resampling + SHAP interactions) → 23 (CTGAN vs cost-sensitive on crashes) → 21 (ensemble + SHAP on NZ road) → 13/22 (XAI surveys) → 20/25 (ML-in-road-safety reviews). The remaining papers (1, 2, 3, 4, 5, 6, 7, 8, 9, 10) provide supporting context on classical NLP for safety, sentiment/text mining adjacent to transportation, and image-based XAI.

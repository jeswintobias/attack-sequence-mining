# Experimental Results & Dataset Benchmarks (V1)

*Note: All numerical metrics reported in this document strictly originate from
code outputs generated during actual pipeline execution. Every statement is
labelled MEASURED (from code output) or ASSUMPTION (design choice).*

---

## 1. Exploratory Data Analysis (EDA) Summary

*Source*: `data/sightings_v2_public.csv` (Center for Threat-Informed Defense / MITRE Engenuity)  
*Raw File Status*: Immutable on disk; all transformations executed in-memory.

| Metric | Measured Value | Viva Significance |
| :--- | :--- | :--- |
| **Total Raw Rows** | **1,048,575** (MEASURED) | Exactly matches Excel's maximum row boundary. |
| **Singletons (Length = 1)** | **757,291 (72.22%)** (MEASURED) | Isolated commodity detections; retained for global unigram prior estimation $P(T)$. |
| **Short Transitions (Length 2–3)** | **283,503 (27.04%)** (MEASURED) | Intermediate detections insufficient for length $\ge 4$ sequence mining. |
| **Multi-Stage Sequences (Length $\ge 4$, collapsed)** | **7,537 rows / 2,721 unique** (MEASURED) | Genuine multi-stage attack campaigns isolated for sequential pattern mining. |
| **Intra-List Repeated Techniques** | **278 rows** (MEASURED) | Deduplicated using first-occurrence rule (not just consecutive repeats). |
| **Corrupted Date Rows** | **14 rows** (MEASURED) | Out-of-range years: 1969 (9), 1980 (3), 1970 (1), 2040 (1). |
| **Fine-Grained Techniques** | **378** (MEASURED) | Unique technique / subtechnique tokens observed. |
| **Collapsed Parent Techniques** | **185** (MEASURED) | Macro-level tactical techniques after stripping subtechniques. |

### 1.1 Deduplication Rule

The project uses **first-occurrence deduplication**: for each sighting row, if a technique
appears more than once anywhere in the list, only the first occurrence is kept.  
Example: `[T1, T2, T1, T3]` → `[T1, T2, T3]`. (MEASURED — implemented in
`deduplicate_first_occurrence()` in `src/preprocessing.py` and `src/split.py`)

This is **not** consecutive-only deduplication. The existing code also contains a
`deduplicate_consecutive()` function that removes only adjacent repeats, but
the pipeline uses `deduplicate_first_occurrence()`. (MEASURED)

### 1.2 Length Statistics (Length $\ge 4$, Collapsed Subtechniques)

| Scope | N | Mean | Median | Std | Skew | Min | Q25 | Q50 | Q75 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All rows** | 7,537 | 6.28 | 6.0 | 2.09 | 1.07 | 4 | 5.0 | 6.0 | 8.0 | 31 |
| **Unique sequences** | 2,721 | 7.12 | 7.0 | 2.47 | 0.86 | 4 | 5.0 | 7.0 | 9.0 | 31 |

(MEASURED — `results/length_stats_ge4.csv`)

**Chart 2 note**: The existing Chart 2 (`02_length_hist_ge4.png`) counts **rows** (not
unique sequences) and uses **uncollapsed** subtechniques, which gives a mean of ~5.5
and median of 5. The collapsed-subtechnique, first-occurrence-deduped row-level stats
are mean 6.28 / median 6.0, and unique-sequence stats are mean 7.12 / median 7.0.
The difference arises because (a) collapsing reduces sequence length, and (b) short
sequences are over-represented among duplicates. (MEASURED)

---

## 2. Global Technique Priors (Singleton Rows, Collapsed)

These base rates are computed from the 757,291 singleton rows with subtechniques
collapsed to parent, and power **Baseline 2** (unigram prior fallback).
Saved to `results/global_technique_priors.csv`. (MEASURED)

---

## 3. Stage A: 60/20/20 Whole-Sequence Stratified Split

Execution parameters: `MIN_SEQ_LEN = 4`, `COLLAPSE_SUBTECHNIQUES = True`,
`RANDOM_SEED = 42`, split ratio 60/20/20. (ASSUMPTION — design choice)

Stratification buckets: {4, 5, 6, 7+} by sequence length. (ASSUMPTION)

### 3.1 Set Sizes

| Set | Unique Sequences | Dup-Weighted Rows | Total (Prefix, Next) Examples | Dup-Weighted Examples | Bucket 4 | Bucket 5 | Bucket 6 | Bucket 7+ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | 1,633 | 4,291 | 8,329 | 17,786 | 281 | 237 | 222 | 893 |
| **Val** | 545 | 1,676 | 2,776 | 7,398 | 94 | 79 | 74 | 298 |
| **Test** | 543 | 1,570 | 2,832 | 7,099 | 93 | 79 | 74 | 297 |

(MEASURED — `results/data_stats.csv`)

### 3.2 Integrity Assertions

| Assertion | Result |
| :--- | :--- |
| No full sequence in train ∩ val | **PASS** (MEASURED) |
| No full sequence in train ∩ test | **PASS** (MEASURED) |
| No full sequence in val ∩ test | **PASS** (MEASURED) |
| Sets partition all 2,721 unique sequences | **PASS** (MEASURED) |

### 3.3 Leakage Analysis

| Metric | Value |
| :--- | :--- |
| Share of val (last, next) pairs seen as consecutive items in any train sequence | **0.9697** (MEASURED) |
| Share of test (last, next) pairs seen as consecutive items in any train sequence | **0.9640** (MEASURED) |

These high values are expected: although no full sequence appears across sets, most
local bigram transitions are shared because attackers reuse common technique pairs
(e.g., T1055 → T1070 is a standard injection-then-cleanup pattern). This is not
data leakage — the model must still learn the correct transition from the full
prefix context. (ASSUMPTION — interpretation)

---

## 4. Order-Signal Permutation Test (Train Sequences Only)

**Goal**: Test whether the ordering of techniques within sighting lists is
statistically non-random, without claiming it is chronological. (ASSUMPTION —
we do not know whether the original list order reflects physical execution time;
we test only whether it is distinguishable from a random permutation.)

**Method**: Mean transition asymmetry over the 30 most frequent techniques,
compared to a null distribution from 200 random shuffles. Following the
directional analysis approach in Li et al. (DeepAG, IEEE TDSC 2023).

| Metric | Value |
| :--- | :--- |
| Real mean asymmetry | **0.6199** (MEASURED) |
| Number of qualifying pairs (total ≥ 20) | **140** (MEASURED) |
| Shuffled mean | **0.0929** (MEASURED) |
| Shuffled 2.5th percentile | **0.0812** (MEASURED) |
| Shuffled 97.5th percentile | **0.1045** (MEASURED) |
| Empirical p-value | **0.0050** (MEASURED) |

**Interpretation**: The real asymmetry (0.62) is far outside the 95% CI of the
shuffled null distribution [0.08, 0.10]. The p-value of 0.005 rejects the null
hypothesis that the ordering is random at the 1% significance level.

**What this shows**: The technique order within sighting lists carries
statistically significant directional signal — transitions A→B and B→A occur
at very different rates. (MEASURED)

**What this does NOT show**: We cannot conclude that the list order represents
physical chronological execution order. The sighting data aggregates co-occurring
techniques from incident reports, and the original reporting order may reflect
analyst conventions, kill-chain-aware tagging, or automated tool output rather
than microsecond-level execution timestamps. (ASSUMPTION — caveat)

---

## 5. Stage B: Prediction Baselines (Validation Only)

All counts from train sequences, weighted by duplicate count. Evaluation strictly
on validation set. Test set never touched.

### 5.1 Overall Metrics

| Model | uw_top1 | uw_top3 | uw_top5 | uw_MRR | wt_top1 | wt_top3 | wt_top5 | wt_MRR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **B1_Majority** | 0.1001 | 0.2453 | 0.3728 | 0.2510 | 0.0761 | 0.1960 | 0.2729 | 0.2110 |
| **B2_UnigramPrior** | 0.0432 | 0.0998 | 0.1084 | 0.1115 | 0.0257 | 0.1171 | 0.1204 | 0.1002 |
| **B3_Markov1 (k=0.001)** | 0.1661 | 0.4308 | 0.5875 | 0.3558 | 0.3715 | 0.6746 | 0.7586 | 0.5515 |
| **B4_Markov2 (m=5)** | 0.2839 | 0.5191 | 0.6538 | 0.4415 | 0.4850 | 0.7324 | 0.8097 | 0.6288 |

(MEASURED — `results/baselines_results.csv`)

**Tuned hyperparameters** (on validation MRR):
- Markov-1 add-k: k = 0.001 (all tested k values gave identical MRR; smallest selected). (MEASURED)
- Markov-2 back-off threshold: m = 5 (best uw_MRR = 0.4415 on validation). (MEASURED)

### 5.2 Majority Baseline from Train Labels

The majority class in training labels (dup-weighted) is **T1070** at **7.56%**.
(MEASURED)

The old figure of 6.22% came from all rows (not train-only) and used uncollapsed
subtechniques. It must not be reused. (MEASURED — conflict resolved)

### 5.3 Metrics by Prefix Length (Validation)

| Model | Prefix Len | uw_top1 | wt_top1 | uw_top3 | wt_top3 | uw_top5 | wt_top5 | uw_MRR | wt_MRR |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1_Majority | 2 | 0.0917 | 0.0525 | 0.2550 | 0.1617 | 0.4183 | 0.2768 | 0.2554 | 0.1834 |
| B1_Majority | 3 | 0.1046 | 0.0483 | 0.2606 | 0.1450 | 0.3817 | 0.2058 | 0.2594 | 0.1906 |
| B1_Majority | 4 | 0.1153 | 0.0826 | 0.2683 | 0.2184 | 0.3792 | 0.2787 | 0.2634 | 0.2161 |
| B1_Majority | 5+ | 0.0964 | 0.1051 | 0.2259 | 0.2381 | 0.3466 | 0.3097 | 0.2409 | 0.2386 |
| B2_UnigramPrior | 2 | 0.0440 | 0.0149 | 0.1101 | 0.0447 | 0.1229 | 0.0489 | 0.1176 | 0.0841 |
| B2_UnigramPrior | 3 | 0.0550 | 0.0358 | 0.1138 | 0.3395 | 0.1193 | 0.3413 | 0.1249 | 0.1741 |
| B2_UnigramPrior | 4 | 0.0399 | 0.0180 | 0.0887 | 0.0503 | 0.0998 | 0.0539 | 0.1062 | 0.0736 |
| B2_UnigramPrior | 5+ | 0.0389 | 0.0301 | 0.0931 | 0.0573 | 0.1004 | 0.0610 | 0.1050 | 0.0775 |
| B3_Markov1 | 2 | 0.1780 | 0.4499 | 0.4165 | 0.5961 | 0.5578 | 0.6641 | 0.3569 | 0.5693 |
| B3_Markov1 | 3 | 0.1908 | 0.1963 | 0.4624 | 0.7035 | 0.6110 | 0.7858 | 0.3802 | 0.4750 |
| B3_Markov1 | 4 | 0.1596 | 0.5151 | 0.4124 | 0.7091 | 0.5987 | 0.8089 | 0.3498 | 0.6420 |
| B3_Markov1 | 5+ | 0.1522 | 0.3572 | 0.4300 | 0.6880 | 0.5862 | 0.7747 | 0.3468 | 0.5410 |
| B4_Markov2 | 2 | 0.2881 | 0.5227 | 0.5284 | 0.7291 | 0.6642 | 0.7959 | 0.4434 | 0.6373 |
| B4_Markov2 | 3 | 0.2734 | 0.3222 | 0.5138 | 0.7070 | 0.6606 | 0.7936 | 0.4344 | 0.5401 |
| B4_Markov2 | 4 | 0.2838 | 0.5704 | 0.5277 | 0.7680 | 0.6718 | 0.8534 | 0.4501 | 0.6899 |
| B4_Markov2 | 5+ | 0.2866 | 0.5192 | 0.5142 | 0.7317 | 0.6397 | 0.8056 | 0.4406 | 0.6475 |

(MEASURED — `results/baselines_by_prefix_len.csv`)

### 5.4 Unseen Context Handling

| Model | Handling |
| :--- | :--- |
| **B1_Majority** | Always predicts the single most frequent train label. Context-independent. |
| **B2_UnigramPrior** | Always predicts from singleton global prior. Context-independent. |
| **B3_Markov1 (k=0.001)** | If last technique not seen in train bigrams, falls back to singleton unigram prior. Otherwise uses add-k=0.001 smoothing. |
| **B4_Markov2 (m=5)** | If bigram context has < 5 observations, backs off to 1st-order Markov. If that context is also unseen, falls back to singleton unigram prior. |

(ASSUMPTION — design choices; follows the Bayesian back-off structure
described in Li et al., DeepAG, IEEE TDSC 2023)


## 8. Additional validation metrics (2026-10-20)

Added macro recall and macro F1 to the baseline, PrefixSpan, negative-rule, and LightGBM evaluators. The macro averages use target classes observed in validation; each sequence contributes total weight 1 for the sequence-balanced versions. Prefix-example macro values are also stored where available. `seq_top_1`, `seq_top_3`, `seq_top_5`, and `seq_mrr` likewise average prefix scores within each full sequence before averaging across sequences. These are the comparison metrics in `results/comparison/all_models_validation_sequence_metrics.csv`.

The common sequence-balanced table includes B1-B6, the best fixed-grid LightGBM configuration (selected by validation MRR), and HalvingRandomSearchCV LightGBM. At the time of this entry the Optuna searches could not be refreshed because the optional `optuna` package was not installed. (Superseded on 2026-10-25: optuna was installed, both Optuna searches were re-run, and `LightGBM_Optuna` now appears in the comparison. See section 10.5.) Validation results are model-selection evidence, not an independent final test estimate.

(MEASURED — generated by rerunning the existing validation scripts; test data was not loaded.)


## 9. XGBoost with Optuna (2026-10-20)

XGBoost was tuned with an 8-trial Optuna TPE search and 3-fold GroupKFold over training sequences. The best training CV unique-sequence MRR was **0.4656**. After refitting the selected model on training data, validation unique-sequence top-1/top-3/top-5 were **0.3356 / 0.5822 / 0.7248**, MRR was **0.5025**, macro recall was **0.1505**, and macro F1 was **0.1446**. Early stopping selected 115 boosting iterations. (MEASURED — `results/xgboost/xgboost_optuna_summary.json`)

Macro metrics use target labels present in validation and equalize each full sequence by weighting its prefixes inversely by its number of prefixes. The held-out test split was not loaded. The Optuna budget was modest and should be described as an initial search, not exhaustive tuning. Detailed settings and output files are in `docs/XGBOOST_SEARCH_GUIDE.md`.


## 10. Correction and re-run (2026-10-25)

Three defects were found in the Part 9 / LightGBM comparison and corrected. All numbers below are
MEASURED from re-executed code. The test split was still not loaded.

### 10.1 Prefix candidate masking (DEC-17)

First-occurrence deduplication means a technique appears at most once per sequence, so the target is
never a member of its own prefix — verified **0 of 8,329** training and **0 of 2,776** validation
examples. No model exploited this. The Markov and PrefixSpan predictors ranked over the whole
173-technique vocabulary and spent top-k slots on techniques already consumed by the prefix, while the
boosted trees could learn the constraint from their `seen_*` features. Part of the trees' measured
advantage was therefore them learning a property of our own label construction.

Masking prefix members before ranking, in every model (validation, sequence-balanced):

| Model | seq MRR before | seq MRR after | Δ |
| :--- | ---: | ---: | ---: |
| B1_Majority | 0.2497 | 0.3254 | +0.0757 |
| B2_UnigramPrior | 0.1174 | 0.1252 | +0.0078 |
| B3_Markov1 | 0.3518 | 0.3935 | +0.0417 |
| B4_Markov2 | 0.4312 | 0.4583 | +0.0271 |
| B5_PrefixSpan | 0.4311 | 0.4588 | +0.0277 |
| XGBoost (same fitted model) | 0.5025 | 0.5033 | +0.0008 |

The negligible tree-model gain confirms they had already learned the constraint. This is a property of
the task as constructed under DEC-03, **not** a claim about adversary behaviour — real attackers repeat
techniques, and a deployment on non-deduplicated traces must drop the mask. It is applied uniformly so
that the model comparison rests on modelling quality rather than on this artifact. (MEASURED)

### 10.2 B6 negative-rule injection does not improve prediction

The Part 5/DEC-13 claim that B6 improves on B5 does not hold.

| Metric (validation) | B4_Markov2 | B5_PrefixSpan | B6_NegativeRules |
| :--- | ---: | ---: | ---: |
| uw MRR | 0.4762 | **0.4755** | 0.4727 |
| seq MRR | 0.4583 | **0.4588** | 0.4540 |
| wt MRR | 0.6457 | **0.6817** | 0.5678 |
| seq macro recall | **0.2031** | 0.1890 | 0.0783 |
| seq macro F1 | **0.1808** | 0.1665 | 0.0579 |

Paired bootstrap over the 545 validation sequences, 1,000 resamples, seed 42:
**mean difference B6 − B5 = −0.0047**, 95% CI **[−0.0176, +0.0078]**, `b6_beats_b5_uw_mrr = False`.

Even in the original unmasked run the CI was [−0.0055, +0.0268] and already contained zero, so the
improvement was never statistically supported; masking removed the confound that produced the positive
point estimate. Two further diagnostics point the same way: the selected rule set fires on **2,770 of
2,776** validation prefixes (99.8%) — a condition that holds almost always cannot discriminate between
candidates — and the B7 positive control (`X ∧ M ⇒ Y`) also sits level with B5.

The mining result is unaffected: rules of the form $X \wedge \neg M \Rightarrow Y$ are discovered with
Fisher exact tests under Benjamini-Hochberg FDR control, and significant rules exist. The negative
result is specifically that **injecting them into a ranking does not improve next-technique
prediction on this dataset**. (MEASURED)

### 10.3 Re-tuned baselines

Hyperparameters were re-tuned on validation MRR under masking. Selections are unchanged
(Markov-1 add-k = 0.001, Markov-2 back-off m = 5); all tested add-k values still give identical MRR,
so add-k smoothing is doing no work on this data. (MEASURED — `results/baselines/baselines_results.csv`)

| Model | uw_top1 | uw_top3 | uw_top5 | uw_MRR | seq_top1 | seq_MRR | seq_macro_recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B1_Majority | 0.1653 | 0.4020 | 0.5811 | 0.3477 | 0.1547 | 0.3254 | 0.0262 |
| B2_UnigramPrior | 0.0450 | 0.1030 | 0.1146 | 0.1206 | 0.0514 | 0.1252 | 0.0271 |
| B3_Markov1_k0.001 | 0.2097 | 0.5058 | 0.6628 | 0.4089 | 0.1982 | 0.3935 | 0.1346 |
| B4_Markov2_m5 | 0.3177 | 0.5738 | 0.6952 | 0.4762 | 0.3026 | 0.4583 | 0.2031 |
| B5_PrefixSpan_sup0.01_conf0.7 | 0.3170 | 0.5720 | 0.6967 | 0.4755 | 0.3030 | 0.4588 | 0.1890 |

B5 remains statistically indistinguishable from B4 (seq MRR 0.4588 vs 0.4583). The PrefixSpan
implementation and its exact-match verification (DEC-08, DEC-09) stand on their own; as a *predictor*,
mined sequential rules did not add value over second-order Markov on this dataset. (MEASURED)

### 10.4 XGBoost harness correction (DEC-16)

The 2026-10-20 XGBoost run selected its tree count by **multiclass log loss** under a **160-tree
ceiling**, while reporting sequence MRR. The two criteria disagree on this 94-class problem. Measured
on the same inner holdout:

| Rounds | Inner-holdout log loss | Inner-holdout sequence MRR |
| ---: | ---: | ---: |
| 115 | 2.2733 | 0.4736 |
| 134 | 2.2781 | 0.4741 |
| 196 | **2.2556** (global min) | 0.4856 |
| 400 | 2.2699 | **0.4923** (still rising) |

Log loss is non-monotone here. It dipped at round 114, which fired patience-20 early stopping at round
135 and reported 115 trees — while its own minimum lay at round 196 and sequence MRR had not levelled
off by round 400. Early stopping triggered on noise, under a ceiling that would have truncated the
model regardless. Because the same rule ran inside every CV fold, the search ranked configurations by
truncated models, so the selected hyperparameters were not reliably best either.

Corrected: stop on sequence MRR, ceiling 400 with patience 30, offer `lossguide` growth alongside
`depthwise`, and match LightGBM's fold count and trial budget.

| Measure | 2026-10-20 | Corrected | Change |
| :--- | ---: | ---: | ---: |
| Training CV sequence MRR | 0.4656 | 0.4830 | +0.0174 |
| Validation sequence MRR | 0.5025 | **0.5233** | +0.0208 |
| Validation sequence top-1 | 0.3356 | 0.3547 | +0.0191 |
| Validation sequence macro recall | 0.1505 | 0.1963 | +0.0458 |

The search had `lossguide` available and did not select it (`depthwise, max_depth=4`). The gain came
from the stopping metric, which let a much higher learning rate (0.187 vs 0.054) be judged on ranking
quality rather than on calibration. (MEASURED — `results/xgboost/xgboost_optuna_summary.json`)

### 10.5 Refreshed model comparison (validation, sequence-balanced)

| Model | Selected on | seq_top_1 | seq_top_3 | seq_top_5 | seq_MRR | seq_macro_recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| B1_Majority | — | 0.1547 | 0.3566 | 0.5277 | 0.3254 | 0.0262 |
| B2_UnigramPrior | — | 0.0514 | 0.1069 | 0.1179 | 0.1252 | 0.0271 |
| B3_Markov1_k0.001 | validation | 0.1982 | 0.4856 | 0.6334 | 0.3935 | 0.1346 |
| B4_Markov2_m5 | validation | 0.3026 | 0.5496 | 0.6755 | 0.4583 | 0.2031 |
| B5_PrefixSpan_sup0.01_conf0.7 | validation | 0.3030 | 0.5484 | 0.6781 | 0.4588 | 0.1890 |
| B6_NegativeRules | validation | 0.2792 | 0.5559 | 0.6867 | 0.4540 | 0.0783 |
| LightGBM_Grid_config9 | **validation** | 0.3693 | 0.6369 | 0.7651 | *0.5410* | 0.2052 |
| LightGBM_Optuna | training CV | 0.3659 | 0.6363 | 0.7643 | **0.5379** | 0.1952 |
| LightGBM_HalvingRandomSearchCV | training CV | 0.3600 | 0.6427 | 0.7627 | 0.5363 | 0.2015 |
| XGBoost_Optuna | training CV | 0.3547 | 0.6051 | 0.7456 | 0.5233 | 0.1963 |

(MEASURED — `results/comparison/all_models_validation_sequence_metrics.csv`)

**How to read this table.** The `Selected on` column matters more than the ranking. Seven of the ten
rows had hyperparameters chosen on the same validation split they are scored on, so their numbers are
tuning scores and are optimistic. `LightGBM_Grid_config9` is the clearest case — it is the best of 12
configurations scored directly on validation — and is shown in italics rather than treated as the
winner. The three training-CV-selected rows are the ones that can be compared on equal terms.

**Matched-protocol head-to-head.** LightGBM_Optuna and XGBoost_Optuna now share fold count, trial
budget, tree ceiling, patience, early-stopping metric, and candidate masking. LightGBM leads by
**0.0146** sequence MRR (0.5379 vs 0.5233), down from the 0.0382 of the uncorrected run. Macro recall
is effectively tied (0.1952 vs 0.1963). The three LightGBM searches span 0.5363-0.5410, a range of
0.005, which is noise.

**Uncertainty.** The only paired bootstrap run in this project had a 95% CI half-width of roughly
0.016 over these 545 validation sequences. Differences below about 0.03 in this table should not be
read as real without a paired test on the specific pair. On that basis the one well-supported ordering
is **boosted trees > B4/B5 Markov and PrefixSpan** (about +0.079 MRR); LightGBM vs XGBoost is not
resolved, and neither is grid vs Optuna vs halving.

**Still outstanding.** No per-pair significance testing, no seed-variance study (everything is
`RANDOM_SEED = 42`), unequal candidate sets across model families (Markov ranks 173 techniques, trees
rank 94), and XGBoost's CV folds use `refit=False`, so its training CV is pessimistic relative to its
validation score. These remain open; see the review notes for the prioritised list.

## 11. Held-out test evaluation (2026-12-04, DEC-26)

The sealed test split (543 sequences, 2,832 prefix examples) was opened once,
after the model was frozen, for five models declared in advance. Each model was
fitted on all 2,178 development sequences and scored with the CV harness
(prefix masking, sequence-balanced metrics). Before the split was read, the
5-fold CV was re-run and LightGBM reproduced MRR 0.5386.

Reproduce (needs the 2024 raw file and `python src/core/split.py` first):

```bash
python src/eval/test_evaluation.py --rerun
```

### 11.1 Test metrics (MEASURED, `results/test/test_summary.csv`)

| Model | top-1 | top-3 | top-5 | MRR | MRR 95% CI | Macro recall | CV MRR |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| B1 Majority | 0.1324 | 0.3709 | 0.5320 | 0.3089 | [0.2960, 0.3219] | 0.0218 | 0.3069 |
| B3 Markov-1 (k=0.001) | 0.2279 | 0.4765 | 0.6322 | 0.4057 | [0.3889, 0.4221] | 0.1438 | 0.4046 |
| B4 Markov-2 (m=5) | 0.3097 | 0.5513 | 0.6780 | 0.4666 | [0.4485, 0.4847] | 0.2267 | 0.4487 |
| B5 PrefixSpan (0.01 / 0.7) | 0.2878 | 0.5437 | 0.6776 | 0.4520 | [0.4337, 0.4710] | 0.1653 | 0.4407 |
| **LightGBM (served)** | **0.3911** | **0.6495** | **0.7624** | **0.5556** | **[0.5385, 0.5731]** | **0.2387** | 0.5386 |

### 11.2 Paired comparisons on test (MEASURED, `results/test/test_paired.csv`)

LightGBM minus each baseline, per sequence, 2,000 bootstrap draws over sequences.

| Baseline | MRR diff [95% CI] | top-1 diff | top-5 diff | CV MRR diff [95% CI] |
| :--- | :--- | ---: | ---: | :--- |
| B1 Majority | +0.2467 [0.2285, 0.2654] | +0.2587 | +0.2304 | +0.2317 [0.2226, 0.2412] |
| B3 Markov-1 | +0.1499 [0.1342, 0.1656] | +0.1632 | +0.1302 | +0.1340 [0.1264, 0.1415] |
| B4 Markov-2 | +0.0890 [0.0737, 0.1032] | +0.0814 | +0.0844 | +0.0898 [0.0830, 0.0967] |
| B5 PrefixSpan | +0.1036 [0.0883, 0.1185] | +0.1033 | +0.0849 | +0.0978 [0.0909, 0.1048] |

All differences are significant. The LightGBM-over-Markov-2 effect is +0.0890
on test against +0.0898 in CV.

### 11.3 By prefix length (example-level, `results/test/test_by_prefix_len.csv`)

| Observed techniques | Examples | Markov-2 MRR | LightGBM MRR | Lead |
| :--- | ---: | ---: | ---: | ---: |
| 2 | 543 | 0.4448 | 0.4701 | +0.025 |
| 3 | 543 | 0.4670 | 0.5284 | +0.061 |
| 4 | 450 | 0.4915 | 0.5822 | +0.091 |
| 5 | 371 | 0.5030 | 0.6130 | +0.110 |
| 6+ | 925 | 0.5124 | 0.6348 | +0.122 |

Markov-2 reads only the last two techniques, so it gains little from a longer
history; LightGBM keeps improving as more of the intrusion is observed.

### 11.4 Calibration and artifact identity (`results/test/test_calibration.json`)

- Probabilities as the app displays them (temperature 1.157, observed
  techniques masked, renormalised): mean top-1 probability **0.419** against an
  observed top-1 hit rate of **0.410**. ECE 0.0711 raw, **0.0154** displayed.
- The shipped `artifacts/lightgbm_model.joblib` and the refitted LightGBM rank
  all 2,832 test prefixes identically.

### 11.5 Reading the result

Every model scores slightly higher on test than in CV, most of all the models
that benefit from more data (LightGBM +0.017, Markov-2 +0.018, Majority +0.002).
The test models fit on all 2,178 development sequences, while each CV fold fits
on about 1,742, which is the likely reason (not separately measured). The CV
MRR lies inside every model's test CI. Four test targets were never a
development target and cannot be ranked by any model.

## 11. Sealed test split, one confirmatory run (2026-11-05, DEC-26)

The 543 test sequences (2,832 examples) were scored once, under a protocol
pre-registered in DEC-26: the shipped LightGBM artifact and three baselines
fitted on the 2,178-sequence development set, masked and sequence-balanced as in
the cross-validated protocol.

| Model | seq MRR | top-1 | top-3 | top-5 | macro recall |
| :--- | ---: | ---: | ---: | ---: | ---: |
| B1 Majority | 0.3089 | 0.1324 | 0.3709 | 0.5320 | 0.0218 |
| B4 Markov-2 | 0.4666 | 0.3097 | 0.5513 | 0.6780 | 0.2267 |
| B5 PrefixSpan | 0.4520 | 0.2878 | 0.5437 | 0.6776 | 0.1653 |
| **LightGBM (shipped)** | **0.5556** | **0.3911** | **0.6495** | **0.7624** | **0.2387** |

Paired LightGBM minus Markov-2: **+0.0890**, 95% CI [+0.0737, +0.1032]
(cross-validated: +0.0898). Calibration on test: ECE 0.0711 -> 0.0154.

(MEASURED -- `results/test/sealed_test_summary.csv`, `results/test/sealed_test_paired.csv`,
`results/test/SEALED_TEST_RUN.json`)

## 12. Spark pipeline and data lake (2026-11-06, DEC-30)

PySpark 4.3.0, local mode, Apple M5 (4 performance + 6 efficiency cores).
Every Spark output equals its independent reference exactly (30 checks,
`tests/test_spark.py`).

| Stage | Input | Parquet | Time | Reproduces |
| :--- | ---: | ---: | ---: | :--- |
| Sightings | 26.9 MB CSV, 1,048,575 rows | 2.7 MB | 9.2 s | 2,721 sequences, 7,537 sightings, 13,937 examples, 967 transition pairs |
| AIT-ADS alerts | 2.81 GB JSON | 25.8 MB | 14.3 s | 2,600,263 alerts, 403,026 ATT&CK-tagged, 8 techniques (DEC-22) |
| CPTC-2018 alerts | 41.8 MB gzip | 3.1 MB | 2.6 s | 331,554 alerts (DEC-23) |

| Mining (training split, sighting-weighted) | Spark | Reference | Identical |
| :--- | ---: | ---: | :--- |
| FP-Growth itemsets, support 0.01 / 0.03 / 0.05 | 2,043 / 849 / 535 | mlxtend: same | yes |
| FP-Growth rules, single consequent, confidence >= 0.5 | 4,034 / 1,817 / 1,202 | mlxtend: same | yes |
| PrefixSpan, support 42 of 4,291, length <= 4 | 1,873 | ours: same | yes |

PrefixSpan runtime, fastest of 3, mining only:

| Rows | Ours, one row per sighting | Spark, 10 cores | Ours, unique sequences |
| ---: | ---: | ---: | ---: |
| 4,291 (1x) | 0.11 s | 0.44 s | 0.08 s |
| 21,455 (5x) | 0.61 s | 0.62 s | 0.08 s |
| 107,275 (25x) | 2.77 s | 1.12 s | 0.06 s |
| 429,100 (100x) | 13.40 s | 3.57 s | 0.06 s |
| 858,200 (200x) | 29.61 s | 5.76 s | 0.06 s |

Spark at 858,200 rows on 1 / 2 / 4 / 8 / 10 cores: 23.5 / 11.8 / 7.5 / 5.9 / 7.1 s
(speed-up 1.0 / 2.0 / 3.1 / 4.0 / 3.3x).

(MEASURED -- `results/spark/pipeline_summary.json`, `results/spark/mining_comparison.csv`,
`results/spark/prefixspan_scaling.csv`, chart `results/spark/prefixspan_scaling.png`)

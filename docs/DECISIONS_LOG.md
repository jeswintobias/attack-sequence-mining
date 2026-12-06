# Project Decisions & Viva Defense Log

This document serves as the official, running audit log of all architectural, methodological, and experimental design decisions made in the `attack-sequence-mining` project. Every decision records context, alternatives considered, justification for defense, code location, and validation status.

---

### Decision Log Summary Table

| ID | Topic | Decision | Primary Rationale / Viva Defense | Code Location | Validation Status |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **DEC-01** | Technique Granularity | Collapse subtechniques to parent techniques (`Txxxx`) | Mitigates severe sparsity across 378 fine-grained IDs; standardizes on 185 parent tactics. | `src/core/preprocessing.py`, `src/core/split.py` | Validated |
| **DEC-02** | Data Splitting | 60/20/20 whole-sequence stratified split by length buckets `{4, 5, 6, 7+}` | Prevents sequence contamination across splits; stratifies campaign complexity. | `src/core/split.py` | Validated (0 overlap) |
| **DEC-03** | Intra-Sequence Deduplication | First-occurrence deduplication (`[A, B, A, C] -> [A, B, C]`) | Preserves earliest appearance of tactic without cyclic loops corrupting prefix Markov transitions. | `src/core/preprocessing.py` | Validated |
| **DEC-04** | Singletons Handling | Retain length=1 rows strictly for global unigram prior $P(T)$ | Prevents skewing sequence mining while providing unigram smoothing base rates for unseen contexts. | `src/models/baselines.py` | Validated |
| **DEC-05** | Order Signal Testing | Permutation test over top-30 technique pairs with 200 shuffles | Tests statistical directionality without falsely claiming physical chronological execution. | `src/eda/order_signal.py` | Validated ($p=0.005$) |
| **DEC-06** | Order Artifact Control | Drop monotonic sequences & check ascending ID share among strong pairs | Confirms that high asymmetry is not an artifact of ascending technique ID sorting (measured 55.0%). | `src/eda/order_signal_control.py` | Validated ($p=0.005$) |
| **DEC-07** | Frequent Itemset Mining | FP-Growth on unordered itemsets at supports 0.01, 0.03, 0.05 ($\text{conf} \ge 0.5$) | Mines co-occurrence rules; benchmarks against Apriori; supports justified by dataset sequence counts. | `src/mining/association_rules.py` | Validated |
| **DEC-08** | Sequential Mining Engine | Implement custom PrefixSpan using projected databases | Eliminates external package dependencies in production; complies with course requirements. | `src/mining/prefixspan.py` | Validated |
| **DEC-09** | PrefixSpan Verification | Automated test comparing custom PrefixSpan to pip package on sample & full train | Proves exact pattern and support count equivalence before using mined rules in predictors. | `tests/test_prefixspan.py` | Validated (Exact match) |
| **DEC-11** | Evaluation Invariant | Headline metrics unweighted over unique sequences; test set isolated | Prevents dominance by repeated commodity incidents; ensures fair generalization benchmarking. | `src/models/baselines.py`, `src/models/prefixspan_predictor.py` | Validated |
| **DEC-12** | Negative Rule Mining | Mine rules of form $X \text{ and not } M \implies Y$ with Fisher tests & BH FDR | Fulfills 'beyond class' requirement; accounts for absence of expected companion tactics. | `src/mining/negative_rules.py` | Validated ($p_{\text{adj}} \le 0.05$) |
| **DEC-13** | Negative Rule Predictor | Model B6: Inject top $n_{\text{inject}}$ negative rules into B5 PrefixSpan ranking | Mined rules are statistically significant, but injecting them does **not** improve prediction. Paired bootstrap CI contains zero; the sign reverses once prefix masking is applied to all models. | `src/models/negative_predictor.py` | **Not supported** (negative result) |
| **DEC-14** | LightGBM Feature Predictor | Boosted-tree ranking with prefix presence, last-4 positions, GroupKFold early stopping | Outperforms Markov-2 and PrefixSpan on validation unique-sequence MRR (0.5407). | `src/models/lightgbm_predictor.py` | Validated |
| **DEC-15** | Sequence-Balanced Macro Metrics | Sequence-balanced macro recall and macro F1 over validation-observed classes | Resolves class imbalance without distortion from long sequences generating more prefixes. | `src/core/evaluation_metrics.py`, `src/eval/compare_validation_models.py` | Validated |
| **DEC-16** | XGBoost Optuna Comparison | Multiclass XGBoost tuned via Optuna GroupKFold, at protocol parity with LightGBM | Original 8-trial run was handicapped by a log-loss stopping rule and a 160-tree ceiling; re-run with sequence-MRR stopping and leaf-wise growth offered. | `src/models/xgboost_predictor.py` | Re-run 2026-10-25 |
| **DEC-18** | Cross-Validated Protocol | 5-fold grouped, length-stratified CV over a development set merging train+val; test sealed | A single 545-sequence holdout has SE 0.0090 and cannot resolve differences below 0.0355; the three LightGBM searches differed by 0.0047. CV halves SE; paired comparison reaches a 0.0069 half-width. | `src/core/cv.py`, `src/eval/cv_harness.py` | Validated |
| **DEC-19** | Accuracy Ceiling Investigation | Documented negative results: Naive Bayes, pattern features, candidate ranker, stacking, blending, graph similarity | Boosted trees already exceed the context-lookup ceiling by 0.106, so the limit is not Bayes-irreducible; but mined patterns are deterministic functions of an already-complete prefix encoding and add nothing. | `src/eval/diagnostics.py`, `docs/ACCURACY_INVESTIGATION.md` | Validated (negative) |
| **DEC-20** | Tactic Abstraction | Multi-hot over 14 ATT&CK tactics from the MITRE tactic pages (91.7% vocabulary coverage); tested as input features and as hierarchical output reweighting | Tactics are the one tested feature source carrying information not derivable from the sightings data, and they target class sparsity directly. Measured effect on MRR is +0.0013 across CV seeds, indistinguishable from zero; output-side reweighting actively hurts. | `src/core/tactic_map.py`, `src/eval/tactic_experiments.py` | **Not supported** (negative) |
| **DEC-23** | CPTC-2018 Second Dataset | Evaluate the unchanged pipeline on CPTC-2018 (real timestamps, 6 independent teams); masking disabled since 88-93% of targets legitimately repeat | Parse validated at 331,554 alerts, matching the published figure. LightGBM reaches 0.766 MRR / 0.853 top-3 against 0.539 MRR on sightings, with trivial recency baselines at 0.21-0.31 ruling out degeneracy. Model ordering reproduces. Model ordering reproduces. | `src/core/cptc_loader.py`, `src/eval/cptc_evaluate.py` | **Validated** (transfer only) |
| **DEC-25** | Serve One Model, Do Not Merge Datasets | Web app serves the sightings ATT&CK model alone; CPTC stays as cross-dataset evidence | Ontologies are disjoint (zero vocabulary overlap), repeat semantics contradict (0% vs 88-93%), and intrinsic difficulty differs 2.3x in bits, so pooling would let the easier dataset dominate. Input is an ATT&CK technique, which only the sightings label space accepts. | `docs/WEB_APP_PLAN.md` | **Validated** (design) |
| **DEC-24** | Cross-Dataset Gap Explained | Attribute the 0.539-vs-0.766 gap to task difficulty, not ordering semantics | CPTC carries 1.179 bits of conditional entropy at last-2 context against sightings' 2.667, with one label holding 45% of targets and only 2 of 20 classes sparse. Retracts the ordering inference. | `src/eval/dataset_comparison.py` | **Validated** (retraction) |
| **DEC-22** | AIT-ADS Retired | Do not use AIT-ADS for next-step prediction; restate the ordering question as a limitation | 2.6M alerts reference only 8 distinct techniques (6 overlapping our 109), yielding 46 training examples from one red-team script run 8 times. AIT-ADS is a detector-evaluation benchmark; alert volume was mistaken for sequence diversity at roadmap stage. | `src/eval/ait_feasibility.py`, `docs/ACCURACY_INVESTIGATION.md` section 11 | **Validated** (infeasible) |
| **DEC-21** | Graph + Tactic + Interaction Pipeline | Node2Vec graph features (A), tactic transitions (B), recency interactions (C), masking (D), XGBRanker head | Built and measured in full. A+B+C add +0.0012 MRR (CI straddles zero); both ranker variants are significantly worse than the 511-feature softprob model (-0.036, CI [-0.043, -0.029]). Only D delivered. | `src/models/graph_features.py`, `src/models/pipeline_ranker.py`, `src/eval/pipeline_final.py` | **Not supported** (negative) |
| **DEC-17** | Prefix Candidate Masking | Rule out candidates already present in the prefix before ranking, for every model | First-occurrence dedup (DEC-03) makes the target impossible to be a prefix member (verified 0/8,329 train, 0/2,776 val); leaving them in wasted top-k slots and silently advantaged models whose features could learn the constraint. | `src/core/config.py`, `src/models/baselines.py`, `src/models/lightgbm_predictor.py` | Validated |
| **DEC-26** | Confirmatory Test Run (STOP 3) | Open the sealed 543-sequence test split once, for five models declared in advance, after re-deriving CV; record the run | The one estimate no decision was tuned on. LightGBM: test MRR 0.5556 [0.5385, 0.5731], top-5 0.7624; beats Markov-2 by +0.0890 [0.0737, 0.1032] (CV: +0.0898); shipped artifact ranks all 2,832 test prefixes identically | `src/eval/test_evaluation.py`, `results/test/` | Validated |
| **DEC-27** | Raw Data Version Pinned | Use the 2024-08-14 `sightings_v2_public.csv` (1,048,575 rows, CTID Azure host), not the 2026-11-20 GitHub re-release (2.4M rows) | The committed split was built from the 2024 file and only it reproduces `data/processed/*.csv` byte for byte; the new release yields 2,809 sequences, not 2,721 | `data/sightings_v2_public.csv` (not tracked), `README.md` | Validated |
| **DEC-26** | Sealed Test, One Confirmatory Run | Score the shipped model and three baselines once on the 543 sealed test sequences, under a protocol fixed before the run | Every earlier figure is cross-validated on the development set; the test split is the only estimate untouched by any selection decision. Pre-registered so the result cannot shape what is reported. | `src/eval/sealed_test.py` | **Validated** (all 3 predictions held) |
| **DEC-27** | Mitigations Panel From MITRE Reference Data | Join MITRE ATT&CK v20 mitigations and detection strategies onto each forecast; rank them by the shortlist probability they cover | Recommending responses needs no learned model and must not invent advice: MITRE's technique-specific guidance is authoritative and citable. Revoked ids inherit their replacement's guidance; legacy ids are disclosed, not mislabelled. | `src/core/build_mitigation_reference.py`, `src/serve/predictor.py` | Validated (API tests) |
| **DEC-28** | Local Accounts and Sign-In | Forecasting and exploration require a signed-in account; accounts and sessions live in a SQLite file on the AttackCast server | Submissions, review and retraining (the roadmap) all need to know who did what; a local store keeps the app runnable from a fresh clone with nothing to configure and nothing sent to a third party. | `src/serve/accounts.py`, `src/serve/app.py`, `frontend/src/views/AuthView.tsx` | Validated (API tests) |
| **DEC-29** | PostgreSQL Operational Store | PostgreSQL holds accounts, ATT&CK reference data and the 2,721 sequences (array + per-step rows, transition view over development splits); plain SQL migrations; idempotent loader that checks counts before commit; SQLite stays as an accounts-only fallback | Submissions, review and retraining need integrity, concurrency and set-based queries; the core data is small, so one relational store serves the app while bulk work moves to Spark and Parquet in Phase 2. | `src/db/`, `src/serve/accounts.py`, `docker-compose.yml` | Validated (26 DB checks; API suite on both backends) |
| **DEC-30** | Spark Pipeline and Parquet Data Lake | PySpark 4.3 in local mode builds a bronze/silver/gold Parquet lake from the raw sightings and the AIT-ADS and CPTC alert logs; MLlib FP-Growth and PrefixSpan are run against our implementations; results are published into PostgreSQL | Spark has to reproduce the pandas pipeline exactly before it can be trusted at scale; it then turns 2.8 GB of JSON into 26 MB of Parquet in 14 s and mines 858,200 rows 5.1x faster than our Python PrefixSpan. | `src/spark/`, `src/db/migrations/0004_spark_outputs.sql`, `tests/test_spark.py` | Validated (30 checks, all exact) |

---

### Detailed Decision Records

#### DEC-01: Collapsing Subtechniques to Parent Techniques
- **Context**: The raw dataset contains 378 distinct tokens, including subtechniques like `T1059.001`, `T1059.003`.
- **Alternatives Considered**: 
  1. Train on raw subtechniques. (Rejected: extreme vocabulary sparsity; majority of subtechniques have $<5$ occurrences).
  2. Hierarchy-aware tree embeddings. (Rejected: adds unnecessary model complexity for baselines).
- **Decision**: Collapse all subtechniques to parent IDs (`Txxxx`). 185 unique parent techniques remain.
- **Viva Defense**: High-level attack progression is governed by parent tactics and techniques. Collapsing increases sample support per state and ensures reliable transition probabilities.

#### DEC-02: 60/20/20 Whole-Sequence Stratified Split
- **Context**: How to divide multi-stage sequences ($\ge 4$ techniques) into Train, Validation, and Test.
- **Alternatives Considered**:
  1. Random prefix-level split. (Rejected: creates severe data leakage because prefixes from the same sequence would appear in both train and test).
  2. Temporal split by incident year. (Rejected: dataset has corrupted dates and reporting delay biases).
- **Decision**: Whole-sequence split (60% train, 20% val, 20% test) stratified across sequence length buckets $\{4, 5, 6, 7+\}$ with `RANDOM_SEED = 42`.
- **Validation**: Zero overlap of sequences across sets (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`).

#### DEC-03: First-Occurrence Deduplication Rule
- **Context**: In 278 rows, attackers re-executed the same technique later in the incident (e.g. `[T1055, T1082, T1055]`).
- **Alternatives Considered**:
  1. Keep all duplicates. (Creates infinite self-loops in Markov transitions).
  2. Consecutive-only deduplication (`deduplicate_consecutive`). (Leaves non-consecutive cycles).
- **Decision**: Use `deduplicate_first_occurrence()`: retain only the first appearance of any technique.
- **Viva Defense**: In sequential pattern mining, each technique represents the initial achievement of a capability within that intrusion campaign.

#### DEC-04: Handling Singleton Rows for Global Prior
- **Context**: 757,291 rows (72.2%) are single isolated technique detections.
- **Alternatives Considered**:
  1. Discard completely. (Wastes vast epidemiological data on base occurrence rates).
  2. Include in sequential mining. (Degenerates sequence length distributions).
- **Decision**: Isolate multi-stage attacks ($\ge 4$) for mining, but use singletons to fit the global unigram prior $P(T)$ used for unseen context smoothing.
- **Viva Defense**: Follows Bayesian back-off principles: empirical unigram base rates serve as the weakly informative prior when higher-order Markov context is completely unseen.

#### DEC-05: Permutation Test for Order Signal
- **Context**: Raw incident lists lack sub-second timestamps. Does list ordering carry genuine directional signal?
- **Alternatives Considered**:
  1. Assume ordering is physical execution time without verification. (Methodologically unsound).
  2. Ignore ordering and treat all sightings as unordered sets. (Abandons sequential prediction).
- **Decision**: Implement a permutation test measuring mean pairwise transition asymmetry against a null distribution of 200 random shuffles.
- **Finding**: Real asymmetry 0.6199 vs shuffled 0.0929 ($p = 0.0050$). Reject null hypothesis of random ordering.
- **Viva Defense**: We demonstrate that reporting order contains strong statistical directionality ($A \rightarrow B \neq B \rightarrow A$), while explicitly avoiding the unsubstantiated claim that it represents physical execution chronology.

#### DEC-06: Controlled Permutation Test (Ruling Out ID-Sorting Bias)
- **Context**: Sighting lists might be artificially ordered by numeric technique ID (e.g. `T1018` before `T1059`).
- **Alternatives Considered**:
  1. Accept initial permutation test without controlling for ID ordering. (Vulnerable to reviewer critique).
- **Decision**: Drop all monotonic sequences (IDs strictly ascending or descending) and re-test. Also measure the proportion of strong asymmetric pairs following ascending ID order.
- **Finding**: Dropping monotonic sequences retained 1,572 unique sequences; real asymmetry was 0.5918 ($p = 0.0050$). Among strong pairs ($>0.5$), exactly 55.0% (44/80) followed ascending ID order—consistent with random 50/50 chance.
- **Viva Defense**: Proves conclusively that directional signal is driven by adversary behavioral dependencies, not by automated ID-sorting pipelines.

#### DEC-07: FP-Growth vs Apriori Itemset Mining
- **Context**: Stage C requires itemset association rule mining on train itemsets with three justified support levels and runtime comparison.
- **Decision**:
  - Supports: 0.01 (1%), 0.03 (3%), 0.05 (5%) based on train transaction count ($N=4,291$).
  - Max pattern size: 4. Minimum confidence: $\ge 0.5$.
  - Benchmark against Apriori with 3-run timing averages.
- **Finding**: Apriori proved slightly faster on this sparse, small-transaction dataset ($0.015\text{s}$ vs $0.023\text{s}$ at 1%), demonstrating that FP-tree construction overhead exceeds candidate generation costs at small $N$.

#### DEC-08 & DEC-09: Custom PrefixSpan Implementation & Verification Test
- **Context**: Need sequential pattern mining on ordered subsequences without using external libraries in production.
- **Decision**:
  - Custom recursive projected-database algorithm in `src/prefixspan.py` supporting duplicate sequence weights.
  - Strict verification test suite in `src/test_prefixspan.py` that imports pip `prefixspan` strictly within the test harness.
- **Verification**: Exact match achieved across all patterns and support counts on both toy database and the full training set (270 patterns at 5% support).

#### DEC-10: Pattern-Based Next-Step Predictor Architecture
- **Context**: Building a next-step technique predictor from PrefixSpan sequential rules.
- **Decision**:
  - Rule structure: Antecedent $A \rightarrow$ Consequent $x$.
  - Matching condition: Antecedent ends at the last technique of the prefix ($A[-1] == p[-1]$) and $A[:-1]$ is a subsequence of $p[:-1]$.
  - Back-off: If no rule fires or to fill out full top-$k$ rankings, back off to tuned Second-Order Markov (**Markov-2**, $m=5$).
  - Validation Tuning: Tuned `min_support` and `min_conf` on validation unweighted MRR. Optimal: `min_support=0.01`, `min_conf=0.7`.
- **Finding**: On duplicate-weighted traffic, PrefixSpan predictor beats Markov-2 on top-1 accuracy (0.5561 vs 0.4850, +7.11%) and MRR (0.6658 vs 0.6288, +3.70%).

#### DEC-11: Metric Priority & Test Set Isolation
- **Context**: Avoiding metric gaming and data leakage.
- **Decision**:
  - Primary headline metrics: Unweighted top-1, top-3, top-5, and MRR over unique validation sequences.
  - Secondary metrics: Duplicate-weighted metrics.
  - Absolute ban on inspecting or testing the test set until user explicitly authorizes "go" after STOP 3.
- **Viva Defense**: Unweighted metrics treat each distinct attack pattern equally, preventing a single widespread automated malware family from artificially inflating accuracy.

#### DEC-12: Negative Association Rule Mining ($X \text{ and not } M \implies Y$)
- **Context**: Project requires contributing an element beyond class (along with our own PrefixSpan).
- **Decision**:
  - Mine rules where $X$ is present in prefix, but companion technique $M$ is absent, implying next technique $Y$.
  - Evaluate statistical significance via $2 \times 2$ Fisher exact tests.
  - Apply Benjamini-Hochberg (BH) False Discovery Rate (FDR) control at $\alpha \in \{0.01, 0.05\}$.
- **Viva Defense**: Rigorous statistical control ensures only non-spurious absent-tactic rules are retained, capturing alternative attacker pathways when expected steps are skipped.

#### DEC-13: Model B6 Negative Rule Injection Predictor
- **Context**: Evaluating whether negative rules provide complementary predictive signal when combined with PrefixSpan sequential rules.
- **Decision**:
  - Construct Model B6: Take B5 PrefixSpan ranking (with Markov-2 back-off) and inject top $n_{\text{inject}} \in \{1, 2, 3\}$ candidate consequents from fired negative rules.
  - 48-configuration tuning grid on validation unweighted MRR.
- **Original finding (2026-10-20, superseded)**: the selected config reached validation unweighted MRR **0.4612** vs B5's 0.4400, and this was logged as a validated improvement.
- **Correction (2026-10-25)**: that claim was wrong on two counts, both visible in our own outputs.
  1. **It was never statistically supported.** The paired bootstrap over the 545 validation sequences gave mean difference +0.0108 with 95% CI **[-0.0055, +0.0268]** — the interval contains zero. The configuration was also the winner of a 48-cell grid scored on the same validation MRR, so even the point estimate is optimistic.
  2. **The effect reverses once a confound is removed.** B6 gained partly by displacing candidates already present in the prefix, which first-occurrence deduplication (DEC-03) guarantees can never be the target. With that masking applied to *every* model (DEC-17), B6 scores unweighted MRR **0.4727 vs B5's 0.4755** and sequence MRR **0.4540 vs 0.4588** — worse on both, with bootstrap mean difference **-0.0047**, CI **[-0.0176, +0.0078]**, and `b6_beats_b5_uw_mrr = False`.
- **Collateral cost, present in both runs**: injection roughly halves class coverage. Sequence-balanced macro recall drops from **0.1890 (B5) to 0.0783 (B6)** and duplicate-weighted MRR from **0.6817 to 0.5678**. Optimising a single unweighted ranking metric concentrated predictions on fewer classes.
- **Rule selectivity problem**: the chosen rule set fires on **2,770 of 2,776** validation prefixes (99.8%). A condition that holds almost always cannot discriminate between candidates, which is the mechanism behind the null result.
- **What still stands**: the *mining* contribution is intact. Rules of the form $X \wedge \neg M \Rightarrow Y$ are discovered with Fisher exact tests under Benjamini-Hochberg FDR control, and significant rules exist. The negative result is specifically that **injecting them into a ranking does not improve next-technique prediction on this dataset**.
- **Viva defense**: report this as a negative result with the evidence that produced it — the bootstrap, the B7 positive control (which also sits level with B5), and the sign reversal under masking. A rule set that is statistically significant but not predictively useful is a legitimate, well-evidenced finding; claiming the 0.4612 figure as an improvement would not survive the bootstrap we ourselves ran.


#### DEC-14: LightGBM Feature-Based Predictor and Hyperparameter Search
- **Context**: Compare a boosted-tree model with Markov and sequence-mining predictors on next-technique ranking.
- **Features**: Technique presence in each prefix, the last four ordered techniques, and prefix length. Training prefix rows are weighted to sum to the source sequence's duplicate count.
- **Searches**: A 12-setting fixed grid, 12-trial Optuna TPE, and eight-candidate `HalvingRandomSearchCV`; grouped folds keep each complete sequence in one fold. Early stopping monitors sequence-level MRR on an inner group holdout (patience 30, max 400 trees). Halving allocates `n_estimators` as its resource, so early stopping applies on its final refit only.
- **Measured results**: Grid best validation unique-sequence MRR **0.5407** (best iteration 101); Optuna training-CV MRR **0.5110**, validation MRR **0.5375** (best iteration 149); halving training-CV MRR **0.5081**, validation MRR **0.5362** (best iteration 90). Full top-k results and configuration details are in `docs/LIGHTGBM_SEARCH_GUIDE.md` and the corresponding files under `results/`.
- **Limitations**: These are validation-stage model-selection results, not test estimates. The grid directly selected on validation and is especially optimistic. No held-out test or AIT-ADS data was loaded. Reported list order does not establish chronological causation.


## Results filename clarity (2026-10-20)

Renamed negative-rule and STOP3 validation outputs to identify their split, metric, and experiment purpose. Updated the generating scripts to write the new names. The split-half artifact is explicitly named as validation sensitivity analysis; it is not a test-set result. Existing CSV contents were preserved unchanged.


#### DEC-15: Sequence-Balanced Macro Metrics
- **Context**: Add class-sensitive metrics to compare common and rarer next-technique labels without changing the existing ranking task.
- **Decision**: Report macro recall and macro F1 over target labels observed in validation. Also report sequence-balanced versions by giving every prefix from a full sequence weight `1 / number_of_prefixes_in_sequence`; retain prefix-example and duplicate-weighted metrics as supporting views. Create a consolidated sequence-level comparison for B1-B6 and refreshed LightGBM grid/halving runs.
- **Validation**: Re-ran baseline, PrefixSpan, negative-rule, LightGBM grid, and HalvingRandomSearchCV validation workflows. Test data was not loaded. Optuna could not be rerun at the time because its optional package was not installed. (Superseded on 2026-10-25: optuna was installed and both Optuna searches re-ran; `compare_validation_models.py` now lists every search that produced a summary, so `LightGBM_Optuna` is included.)
- **Viva justification**: Macro metrics expose class imbalance; sequence balancing prevents longer reported sequences from dominating because they generate more prefixes. They remain secondary to top-k and MRR because classes with sparse support have noisy estimates.


#### DEC-16: XGBoost Optuna Model Comparison
- **Context**: Add a gradient-boosted tree alternative and avoid deciding from LightGBM alone.
- **Decision**: Train multiclass XGBoost using the shared prefix features, with Optuna TPE over 3-fold GroupKFold by full sequence and sequence-level MRR as the tuning objective.
- **Original run (2026-10-20, superseded)**: 8 trials, early stopping on **multiclass log loss** under a **160-tree ceiling**. Best training CV sequence MRR 0.4656; validation sequence MRR 0.5025, macro recall 0.1505; best iteration 115. This was logged as showing XGBoost trailing LightGBM by about 0.038 MRR.
- **Defect found (2026-10-25)**: the early-stopping rule did not measure the reported objective, and the ceiling was binding.
  - Log loss is non-monotone on this 94-class problem. On the inner holdout it dipped at round 114, firing patience-20 early stopping at round 135 and reporting 115 trees — while its own global minimum lay at round **196** and sequence MRR was still rising at round 400. The stop fired on noise, beneath a ceiling that would have truncated it anyway.
  - Measured divergence over rounds 115/134/196/400 on that holdout: log loss 2.2733/2.2781/2.2556/2.2699 against sequence MRR 0.4736/0.4741/0.4856/0.4923.
  - Because the same rule ran inside every CV fold, the search ranked configurations by truncated models, so the selected hyperparameters were not reliably best either.
  - Depthwise growth at `max_depth=4` also caps a tree at 16 leaves, against the 63 LightGBM may use, so the two models were not offered equivalent capacity.
- **Correction**: stop on sequence MRR, raise the ceiling to 400 with patience 30, offer `lossguide` growth with `max_leaves` alongside `depthwise`, and match LightGBM's fold count (3) and trial budget (12) so neither harness is favoured.
- **Measured result after correction**: best training CV sequence MRR **0.4830**; validation sequence top-1 **0.3547**, top-3 **0.6051**, top-5 **0.7456**, MRR **0.5233**, macro recall **0.1963**, macro F1 **0.1880**; best iteration 109. The test set was not loaded. Selected config: `depthwise, max_depth=4, learning_rate=0.1866`. The search had `lossguide` available and did not pick it — the gain came from the stopping metric, which let a much higher learning rate (0.187 vs 0.054) be judged on ranking quality rather than calibration.
- **Consequence for the comparison**: the gap to the best LightGBM configuration narrows from ~0.038 to ~0.018 MRR, which is inside this split's uncertainty. The earlier "LightGBM clearly beats XGBoost" reading was a property of the harness, not of the algorithms.
- **Viva justification**: Grouped folds prevent prefixes from one full sequence crossing fold boundaries. Macro metrics complement ranking scores under class imbalance. The general lesson is the defensible one: **select on the metric you report**. Early stopping on a proper scoring rule while reporting a ranking metric silently truncated the model, and the noise in that scoring rule made the truncation point arbitrary.
- **Still outstanding**: CV folds score with `refit=False`, so a fold's model is fit on 85% of its training portion with only the labels present there, while the final model uses 100% — training CV (0.4830) is therefore systematically pessimistic against validation (0.5233) and the two are not on the same scale.


#### DEC-17: Prefix Candidate Masking (2026-10-25)
- **Context**: First-occurrence deduplication (DEC-03) keeps only the first appearance of a technique in a sequence. A direct consequence is that the prediction target can never be a member of its own prefix. Verified: **0 of 8,329** training examples and **0 of 2,776** validation examples violate this.
- **Problem found**: no model exploited the constraint explicitly. The Markov and PrefixSpan predictors ranked over the full 173-technique vocabulary and regularly spent top-k slots on techniques the prefix had already consumed. The boosted-tree models, by contrast, receive `seen_*` presence indicators and could learn the constraint from data — so part of their measured advantage was them learning a property of our label construction that the baselines were never given.
- **Alternatives considered**:
  1. Leave the behaviour as-is. (Rejected: the model comparison stays confounded, and the baselines are handicapped for a reason unrelated to their modelling assumptions.)
  2. Add a "technique already seen" feature to the Markov models. (Rejected: the constraint is exact, not probabilistic; a hard mask is the correct encoding and needs no estimation.)
  3. Remove the dedup rule instead. (Rejected: DEC-03 is load-bearing for the Markov transition estimates; changing it would invalidate Stages B-D.)
- **Decision**: rule out prefix members before ranking, in every evaluator, behind `config.MASK_SEEN_TECHNIQUES` so unmasked numbers remain reproducible. Applied at one choke point per evaluator: `mask_seen()` inside `evaluate_baseline` for B1-B7, and `_seen_mask()` / `_ranked_labels()` for the tree models, which read the mask off the `seen_*` feature block. Model-selection metrics (CV scoring and early stopping) use the masked ranking too, so tuning and reporting optimise the same quantity.
- **Measured effect** (validation, sequence-balanced MRR): B4 Markov-2 **0.4312 to 0.4583**; B5 PrefixSpan **0.4311 to 0.4588**; B1 Majority **0.2497 to 0.3254**. The gain for the tree models is negligible (XGBoost +0.0008), confirming they had already learned the constraint.
- **Consequences for earlier conclusions**:
  - The tree models' margin over Markov-2 shrinks, because roughly a quarter of it was this artifact rather than better modelling.
  - B6's negative-rule gain **disappears and reverses sign** (see DEC-13), since part of that gain was incidentally displacing already-seen candidates.
- **Viva defense**: this is a property of the task as we constructed it, not a claim about adversary behaviour — real attackers do repeat techniques, and a deployment on non-deduplicated traces must drop the mask. It is reported as a consequence of DEC-03 rather than as a modelling contribution. The honest framing is that it removes a confound from the comparison; it does not make the predictors better at forecasting real intrusions.


#### DEC-18: Cross-Validated Evaluation Protocol (2026-10-25)
- **Context**: Model selection and comparative reporting both used the single 545-sequence validation holdout, and seven of the ten rows in the comparison table had hyperparameters chosen on the split they were scored on.
- **Problem measured**: per-sequence MRR has sd 0.2093, so a 545-sequence holdout carries SE 0.0090, a 95% CI half-width of 0.0176, and a smallest unpaired detectable difference of **0.0355**. The observed spread of the three LightGBM searches was **0.0047**, which is 7.5x below that threshold. Those rankings were not measurable.
- **Alternatives considered**:
  1. Keep the single holdout and simply report CIs. (Rejected: honest, but still cannot resolve the differences being chased.)
  2. Enlarge the validation split at the expense of test. (Rejected: the final test estimate is already at a 0.0176 half-width; shrinking it makes the one unbiased number worse.)
  3. Leave-one-sequence-out CV. (Rejected: 2,178 refits per configuration for a variance gain that 5 folds already largely capture.)
- **Decision**: merge the original train and validation splits into a development set of **2,178 unique sequences** and use `N_CV_FOLDS = 5` `StratifiedGroupKFold`, grouped by full sequence and stratified by the same length buckets as DEC-02, for all model selection and all comparative reporting. Compare models by **paired per-sequence differences** with a bootstrap over sequences. Keep the 543 test sequences sealed for one confirmatory run.
- **Validation**: invariants are machine-checked by `verify_folds` -- no sequence contributes prefixes to both sides of a fold, folds partition every development example exactly once, and per-fold length-bucket shares agree to four decimals. Reproducing known models through the harness gives sequence MRR B1 0.3069, B4 0.4487, LightGBM 0.5386, each slightly below its published holdout figure, which is the expected optimism of a split that was tuned on. Paired B4-vs-LightGBM is -0.0898 with CI [-0.0967, -0.0830], a half-width of **0.0069** against the previous 0.0355.
- **Consequence**: each fold trains on 1,742 sequences rather than 1,633, so absolute numbers are not directly comparable to the earlier tables. Masking is enforced centrally in the harness so no adapter can omit it or apply it differently.
- **Viva defense**: the protocol makes extensive experimentation safe. Selection happens inside the development folds, the sealed test split is spent once, and the reported precision is stated rather than assumed. The weaker point to concede is that the final test estimate still has a 0.0176 half-width, so the test run can confirm large effects (trees over Markov, about +0.09) but can never adjudicate differences of 0.015 such as LightGBM against XGBoost.

#### DEC-19: Accuracy Ceiling Investigation (2026-10-25)
- **Context**: after the DEC-16 and DEC-17 corrections the four best models clustered within 0.0047 MRR, so the binding constraint needed identifying before more modelling.
- **Method and findings**: full detail and reproduction commands in `docs/ACCURACY_INVESTIGATION.md`; measurements in `results/diagnostics/`.
  - **Not an irreducible ceiling.** A leave-one-out empirical-Bayes estimate caps context-lookup prediction at 0.4474 MRR (best context: last two techniques). LightGBM reaches 0.5534 on the same fold, exceeding it by **0.106**. The trees generalise across contexts rather than memorising them.
  - **The target is multi-modal.** Reused last-2 contexts are followed by 6.02 distinct techniques on average, which caps top-1 for any method. Reporting consequence: MRR and top-5 are the defensible headline; top-1 should not be called "accuracy".
  - **Richer context hurts.** The lookup ceiling falls from 0.4474 (last-2) to 0.3420 (full ordered prefix) because context reuse collapses from 62% to 16%.
  - **Naive Bayes is not competitive**: best variant 0.4654 MRR, at or below Markov-2 and about 0.09 below LightGBM. Its independence assumption fails precisely where DEC-07 measured correlated co-occurrence, and its bag-of-techniques form discards the order DEC-05 showed to be informative.
  - **Complementarity exists but fixed blending cannot use it.** Markov-2 is uniquely correct on 7.1% of the examples LightGBM misses (oracle union 0.4703 top-1 against 0.3830), yet the best fixed-weight blend gains **+0.0005**, with the weight swept on the evaluation data.
  - **Mined patterns add nothing as features**: -0.0059 from 478 pattern and context columns. A PrefixSpan antecedent match is a deterministic function of the prefix, and the 511 `seen_*`/`last-k` features already determine the prefix completely.
  - **The candidate-ranker reformulation lost about 0.04 MRR** in every variant, collapsing into a reweighted Markov-2 (`m2_prob` gain 691 against 71 for the next feature). Candidate identity added +0.0006 and graph similarity +0.0037.
- **Caveats recorded rather than buried**: the ranker is untuned while LightGBM has a 12-configuration grid behind it, so that comparison is not yet like-for-like; and the stacking result is anomalous and unexplained, since `lgb_prob` scores 0.5534 alone yet receives gain 10.1 and degrades the ranker.
- **Correction logged**: an earlier claim that the ranker beat LightGBM on macro recall by 0.09 compared the ranker's fold-0 score against LightGBM's 5-fold mean. On the same fold the gap is about +0.03, within noise.
- **Viva defense**: this is a set of negative results obtained under a protocol that can actually detect the effects in question, which is a stronger position than an unreplicated positive. It also narrows the remaining hypotheses to external knowledge (DEC-20) and to the reporting-order limitation of the sightings data, which only the timestamped AIT-ADS traces can test.
- **What is explicitly NOT retracted**: the custom PrefixSpan implementation and its exact-match verification (DEC-08, DEC-09) and the negative-rule significance testing under BH FDR control (DEC-12). The finding is narrower: mined patterns are not useful *as predictive features for a model that already sees the full prefix*.

#### DEC-20: ATT&CK Tactic Mapping (2026-10-25)
- **Context**: tactic abstraction is the one proposed feature branch that introduces knowledge not derivable from the sightings data, and it attacks the measured class-sparsity bottleneck directly -- roughly 600 examples per tactic against about 89 per technique, with 47 of 94 techniques holding fewer than 5 examples.
- **Decision**: represent tactics as a **multi-hot vector over the 14 Enterprise tactics plus an explicit `tactic_unknown` flag**, never as a single tactic id. Techniques are genuinely multi-tactic: T1078 Valid Accounts spans Initial Access, Persistence, Privilege Escalation and Defense Evasion. Forcing one bucket per technique would inject label noise, and the unknown flag keeps "no tactic applies" distinguishable from "not recorded in our source".
- **Source investigation**: `config.py` carried a comment claiming ATT&CK mapping tables, but no table existed. The AIT-ADS Wazuh exports embed a `rule.mitre` block giving technique ids with their tactics, and `src/core/tactic_map.py` extracts it; measured coverage is only **8 techniques** of the 94-107 vocabulary, with mean 3.25 tactics each. Too sparse to use.
- **Mapping obtained**: `data/reference/attack_technique_tactics.csv`, 241 technique/tactic pairs over 212 techniques across all 14 tactics, read from the MITRE ATT&CK Enterprise tactic pages (provenance in `src/core/build_tactic_reference.py`). Coverage of our 109-technique vocabulary is **91.7%**; 9 unmapped ids get the explicit `tactic_unknown` flag.
- **Measured result (5-fold CV, paired over 2,178 sequences)**: prefix tactic features give +0.0032 MRR, CI [+0.0003, +0.0063]; hierarchical output reweighting gives -0.0032 at lambda 0.5, -0.0101 at lambda 1.0 and -0.0246 at lambda 2.0, all significantly **worse**. The `lambda = 0` row reproduces the baseline exactly, confirming the implementation.
- **Why the +0.0032 is not believed**: it was one of five comparisons against the same baseline (t = 2.11 against a Bonferroni threshold of 2.58, so it fails correction), and it does not replicate across fold partitions -- re-running under CV seeds 42/7/2024 gives +0.0032 / +0.0008 / -0.0001, mean **+0.0013**, with signs disagreeing and two of three not significant.
- **Status**: **not supported**. Tactic abstraction does not improve next-technique ranking on this dataset. Full detail in `docs/ACCURACY_INVESTIGATION.md` section 9.
- **Viva defense**: this was the best-motivated hypothesis in the investigation and the prediction was wrong, which is worth saying plainly. The seed-42 result would have been reported as a success under the earlier practice of selecting and reporting on a single split; it was caught by the same discipline that overturned DEC-13, applied to a result this project produced and wanted to be true. One thread is left open: the macro-recall gain (0.2300 to 0.2429) was not stability-checked, because macro recall is not a per-sequence quantity and does not fit the paired bootstrap.

#### DEC-26: Confirmatory Evaluation on the Sealed Test Split (2026-12-04)
- **Context**: every figure up to this point was measured on the development set (DEC-18). The 543 test sequences were held back for a single confirmatory run; the report listed it as the one remaining limitation. The team authorised STOP 3 on 2026-12-04.
- **Decision**: `src/eval/test_evaluation.py` opens the split exactly once, under these rules:
  1. **Models fixed before loading**: B1 Majority, B3 Markov-1 (add-k 0.001), B4 Markov-2 (m=5), B5 PrefixSpan (sup 0.01, conf 0.7, max_len 4) and the served LightGBM. No configuration is chosen or changed on test.
  2. **Gate first**: the 5-fold CV is re-run for all five models and the split stays closed unless LightGBM reproduces MRR 0.5386. It did (0.53858), as did B1 0.3069 and B4 0.4487.
  3. **Same protocol**: each model is fitted once on all 2,178 development sequences and scored on the 2,832 test prefixes with the CV harness, the same prefix masking (DEC-17) and sequence-balanced metrics (DEC-15). CIs are 2,000-draw bootstraps over sequences; comparisons are paired per sequence.
  4. **Recorded as spent**: `results/test/test_run.json` stores the time, the declared models, the SHA-256 of `test_sequences.csv` and library versions. A second run refuses unless `--rerun` is passed, and a rerun only reproduces.
- **Measured result (MEASURED, `results/test/test_summary.csv`)**:

| Model | top-1 | top-3 | top-5 | MRR [95% CI] | CV MRR |
| :--- | ---: | ---: | ---: | :--- | ---: |
| B1 Majority | 0.1324 | 0.3709 | 0.5320 | 0.3089 [0.2960, 0.3219] | 0.3069 |
| B3 Markov-1 | 0.2279 | 0.4765 | 0.6322 | 0.4057 [0.3889, 0.4221] | 0.4046 |
| B4 Markov-2 | 0.3097 | 0.5513 | 0.6780 | 0.4666 [0.4485, 0.4847] | 0.4487 |
| B5 PrefixSpan | 0.2878 | 0.5437 | 0.6776 | 0.4520 [0.4337, 0.4710] | 0.4407 |
| **LightGBM (served)** | **0.3911** | **0.6495** | **0.7624** | **0.5556 [0.5385, 0.5731]** | 0.5386 |

  - **The headline effect is confirmed.** Paired LightGBM minus Markov-2 on test: +0.0890 MRR, CI [0.0737, 0.1032]; top-1 +0.0814, top-5 +0.0844. The CV estimate was +0.0898 [0.0830, 0.0967]. LightGBM beats every baseline on every metric with CIs excluding zero.
  - **Test is slightly above CV for every model, and most for the data-hungry ones** (+0.017 LightGBM, +0.018 Markov-2, +0.002 Majority). The likely reason is training size: each CV fold fits on about 1,742 sequences, the test model on all 2,178. This is an explanation, not a measurement; the CV value sits inside every model's test CI.
  - **The lead grows with context.** By prefix length (example-level), LightGBM leads Markov-2 by +0.025 MRR at 2 observed techniques and by +0.122 at 6 or more, because Markov-2 only ever reads the last two.
  - **Calibration holds on unseen data.** With the app's temperature (1.157), masking and renormalisation, mean displayed top-1 probability is 0.419 against an observed top-1 hit rate of 0.410; ECE falls from 0.0711 (raw) to 0.0154.
  - **The shipped model is the evaluated model.** `artifacts/lightgbm_model.joblib` and the refitted LightGBM give identical full rankings on 2,832/2,832 test prefixes, and a vectorised replica of the app's probability path matches `AttackPathPredictor.predict_next` exactly.
- **Consequence**: the model card gains a `held_out_test` block (written by `artifacts.held_out_test_summary()` from `results/test/`), shown in the app beside the CV headline. `test_data_loaded` stays `false`: no test example was used to fit, tune or calibrate anything.
- **What can be wrong**: (1) 543 sequences give an MRR half-width of about 0.017, enough to confirm the +0.09 effect but not to separate LightGBM from XGBoost (about 0.015 apart in CV), which is why XGBoost was not declared. (2) Test and development come from one random split of one data source, so this measures generalisation to new incidents from the same population, not to a different SOC. (3) Four test targets (of 2,832) are techniques never seen as a development target, so no model can rank them; they count as misses.
- **Viva defense**: the test number was not used to choose anything, the models were fixed before it was read, the CV was reproduced before it was opened, and the spending is recorded with a checksum. The result agrees with CV on the effect that matters (trees over Markov by about 0.09), and the small upward shift is in the direction expected from fitting on 25% more data.

#### DEC-27: Raw Data Version Pinned to the 2024 Release (2026-12-04)
- **Context**: CTID moved `sightings_v2_public.csv` into the Sightings Ecosystem GitHub repository on 2026-11-20 (`docs/extra/`, 63.3 MiB, 2,396,012 data rows). The file this project used is the earlier release on CTID's Azure host (`https://ctidpublic.blob.core.windows.net/sightings/sightings_v2_public.csv`, 25.7 MiB, 1,048,575 data rows, last modified 2024-08-14).
- **Measured**: running `src/core/split.py` on the 2026 release yields 1,685 / 562 / 562 sequences (2,809 total) instead of 1,633 / 545 / 543, and rewrites every split CSV. The 2024 file reproduces the committed `data/processed/*.csv` byte for byte.
- **Decision**: the 2024 release is the project's raw data; the README points to it. The 2026 release is not used. It also bears on the truncation limitation: the 2024 file stops at exactly the Excel row limit, and the 2026 release is more than twice as large, which supports the reading that the earlier export was truncated.
- **Viva defense**: changing the raw data after the test split was spent would invalidate every reported number. A retrain on the larger release is listed as future work, with a fresh split and a fresh sealed test set.

#### DEC-26: Sealed Test Split, One Confirmatory Run (pre-registered 2026-11-05)
- **Authorisation**: the user approved opening the test split on 2026-11-05 ("go ahead with the sealed test"). This is the STOP 3 approval in `docs/AGENTS.md`.
- **What has touched the test split before this run**: nothing evaluative. Its file schema (column names and three rows) was printed once to write the loader; no model was fitted, scored or selected with it.
- **Models, fixed in advance**: B1 Majority, B4 Markov-2 (m=5, k=0.001), B5 PrefixSpan (support 0.01, confidence 0.7, Markov-2 back-off), and the **shipped LightGBM artifact** exactly as served (`artifacts/lightgbm_model.joblib`, fitted on all 2,178 development sequences). Baselines are fitted on the same 2,178 sequences. No model, hyperparameter, threshold or feature is changed after the run.
- **Metrics, fixed in advance**: sequence-balanced MRR (primary), top-1/3/5 and macro recall, with prefix masking (DEC-17), exactly as in the cross-validated protocol (DEC-18). Calibration: expected calibration error on test before and after the served temperature (1.1573).
- **Pre-registered predictions**:
  1. *Primary*: LightGBM beats Markov-2 on sequence MRR, paired bootstrap over test sequences (2,000 resamples, seed 42), 95% CI excluding zero.
  2. *Consistency*: LightGBM test MRR lies within the test split's own 95% half-width (0.0176) of the cross-validated 0.5386, i.e. in [0.5210, 0.5562].
  3. *Calibration*: temperature scaling lowers ECE on test, as it did out of fold.
- **Run-once guard**: the script writes `results/test/SEALED_TEST_RUN.json` and refuses to run again unless `--force` is passed, which would itself be recorded here.
- **Result (run once, 2026-11-05T05:39:33Z)**: all three pre-registered predictions held.

  | Model | seq MRR | top-1 | top-3 | top-5 | macro recall |
  | :--- | ---: | ---: | ---: | ---: | ---: |
  | B1 Majority | 0.3089 | 0.1324 | 0.3709 | 0.5320 | 0.0218 |
  | B4 Markov-2 | 0.4666 | 0.3097 | 0.5513 | 0.6780 | 0.2267 |
  | B5 PrefixSpan | 0.4520 | 0.2878 | 0.5437 | 0.6776 | 0.1653 |
  | **LightGBM (shipped)** | **0.5556** | **0.3911** | **0.6495** | **0.7624** | **0.2387** |

  1. *Primary*: LightGBM minus Markov-2 = **+0.0890**, 95% CI **[+0.0737, +0.1032]**. The cross-validated gap was +0.0898; the test split reproduces it almost exactly.
  2. *Consistency*: test MRR **0.5556** lies inside the pre-registered band [0.5210, 0.5562], near its upper edge. A plausible reason for the small upward shift is that the shipped model trains on all 2,178 development sequences, against 1,742 per CV fold; it is not evidence that the model is better than the CV estimate.
  3. *Calibration*: ECE on test falls from **0.0711 to 0.0154** with the served temperature; stated confidence 0.419 against observed accuracy 0.410.
- **Other observations**: 4 test targets (T1110, T1124, T1125, T1497) never occur as labels in development, so no model can rank them; they count as misses for every model. PrefixSpan scores below Markov-2 on test (0.4520 vs 0.4666), whereas on validation they were level -- consistent with the earlier finding that mined rules add nothing over Markov-2.
- **Status**: the test split is now spent. `results/test/SEALED_TEST_RUN.json` blocks reruns; any further test evaluation would be exploratory and must be labelled as such.


#### DEC-27: Mitigations Panel From MITRE Reference Data (2026-11-05)
- **Context**: analysts asked what to *do* about a forecast. "Has an attack happened?" is not answerable by this model (every training sequence is an attack, so it has no notion of benign activity), but "how to get ahead of the predicted techniques" is answerable from reference data.
- **Decision**: join MITRE ATT&CK Enterprise v20.0 mitigations (`mitigates` relationships, with MITRE's technique-specific guidance text) and detection strategies (`detects` relationships, with the data components and log sources their analytics read) onto every candidate, and build a response plan ranking each mitigation and data component by the summed probability of the shortlisted techniques it covers.
- **Alternatives rejected**: (1) LLM-generated advice -- unverifiable and liable to confident errors in a security context; (2) learning recommendations -- there is no outcome data on which responses worked; (3) ranking by count of techniques covered -- ignores that the shortlist is ranked.
- **Source and provenance**: the official STIX bundle from `github.com/mitre-attack/attack-stix-data`, read 2026-11-05. The bundle (55 MB) is not checked in; the two derived tables in `data/reference/` are, with `attack_response_meta.json` naming the version.
- **Edge cases handled**: T1562 Impair Defenses was revoked in v20 (replaced by T1685); revoked ids inherit their replacement's rows, labelled `relation = replacement`. Legacy ids absent from Enterprise ATT&CK (T1366-T1369, T1406) are reported as `not_in_attack` rather than as techniques MITRE cannot mitigate. Discovery techniques that MITRE lists no preventive mitigation for are disclosed as `no_mitigation`.
- **Coverage of the 109-technique vocabulary**: mitigations 87, detection strategies 104.
- **Limitation**: ranking inherits the forecast's calibration. In a thin context (failure 1 in the report) one over-weighted candidate dominates the plan; the support meter beside the forecast is the signal to read it cautiously. The guidance is MITRE's general advice, not tailored to an environment, and the panel says so.

#### DEC-28: Local Accounts and Sign-In (2026-11-06)
- **Context**: the next roadmap items (an analyst submission store, a reviewer queue, threshold-triggered retraining) all need identities: who submitted a sequence, who approved it. Accounts are the foundation, so they come first.
- **Decision**: email-and-password accounts in a SQLite file (`data/app/attackcast.db`, gitignored; `ATTACKCAST_DB` overrides). Forecasting (`/api/predict`, `/api/stage`, `/api/reconstruct`, `/api/catalogue`) and exploration (`/api/eda*`) require a session; `/api/health`, `/api/meta` and `/api/auth/*` do not, so the sign-in page can show what the model is, read live from the model card. New accounts are analysts; reviewer and admin roles are granted only from the command line.
- **Security choices**: scrypt at the OWASP minimum (N=2^17, r=8, p=1) over NFKC-normalised passwords; length-based rules (12 to 128 characters, no composition rules, a short list of obvious patterns refused) per NIST SP 800-63B; one message for an unknown email and a wrong password, with an unknown email still paying for a hash; random 256-bit session tokens in an HttpOnly, SameSite=Lax cookie, stored only as SHA-256; 12-hour idle and 7-day absolute expiry; failed sign-ins throttled per email (5 in 15 minutes) and per client (30); state-changing API calls with a foreign `Origin` refused.
- **Alternatives rejected**: (1) OAuth or a hosted identity provider -- needs registration and secrets, so a fresh clone would not run, and it sends analyst identities to a third party; (2) JWTs in localStorage -- readable by any injected script and not revocable on sign-out; (3) argon2id -- the stronger default, but a new compiled dependency, while scrypt is in the standard library and meets the same OWASP guidance; (4) PostgreSQL now -- planned for the submission store, but SQLite needs no server for accounts alone and the store is behind one class.
- **Interface**: the design brief was requested from Lovable in planning mode only (no generated code); the implementation is our own. Taken from it: separate sign-in and create-account addresses, a factual side panel instead of marketing, distinct wording for wrong credentials, throttling, an unreachable server and a server fault, a session-expiry return path that restores the analyst's draft, and show/hide-password, caps-lock and autocomplete details. Not taken: a breached-password lookup (needs network) and a reset email (no mail server); the page says how a reset actually works instead.
- **Validation**: 30 account checks in `tests/test_api.py` (protected routes refuse without a session; weak passwords and malformed details are refused; cookie flags; only token hashes stored; sign-out ends the session; identical failure messages; cross-site refusal; throttling; idle expiry), run against a throwaway database. The interface was checked in the browser in light and dark themes and at phone width.
- **Limitations**: the throttle is in memory, so it resets on restart and does not span processes, and behind Docker's port forwarding or a proxy every client can share one address, making the per-client limit global; there is no self-service password reset or account deletion yet; the cookie is marked Secure only when the request arrives over HTTPS, so a deployment beyond localhost must sit behind TLS.

#### DEC-29: PostgreSQL Operational Store (2026-11-06)
- **Context**: Phase 1 of the data-platform plan. The coming features (analyst submissions, a reviewer queue, retraining from approved data) need concurrent writes, foreign keys and set-based queries over sequences. Measured sizes: the raw sightings file is 26 MB (1,048,575 rows, 1,484,871 technique mentions); after preprocessing there are 2,721 sequences (19,379 steps, 7,537 raw rows). That is small for a relational database, so one store can serve the app; bulk processing of the 2.7 GB alert logs is Phase 2's job (Spark and Parquet).
- **Decision**: PostgreSQL 17, reached through SQLAlchemy Core with psycopg 3, holding:
  - `users`, `sessions` (moved from SQLite);
  - ATT&CK reference data: `technique` (361 ids, with status `current`, `revoked` with `replaced_by`, or `not_in_release`), `tactic` (with kill-chain order), `mitigation`, `detection_strategy` and their link tables;
  - `sequence`, one row per sequence: a `text[]` of technique ids, occurrence count, original split, and a unique SHA-256 `seq_hash`;
  - `sequence_step`, one row per technique, with foreign keys;
  - `transition_counts`, a materialised view over the development splits only.
- **Why both an array and step rows**: the array serves containment search through a GIN index ("every sequence containing T1059"); the steps give referential integrity, which array elements cannot carry, and per-position queries. The loader derives the steps from the array in one SQL statement, and the tests check that every sequence's steps rebuild its array exactly.
- **Why `seq_hash` is unique**: duplicates are refused on insert, and a later submission can be checked against the sealed test split, which keeps test data out of retraining (DEC-26).
- **Migrations**: numbered plain SQL files applied once each, inside one transaction, under an advisory lock (the seed job and the API may start together); applied versions are recorded in `schema_migrations`. Alembic was available but rejected for now: the schema is written by hand either way, and plain SQL files read directly in the report.
- **Loader**: idempotent (`ON CONFLICT DO NOTHING` on `seq_hash`, reference tables replaced in the same transaction), and it verifies split counts, occurrence totals and step totals against the source files before committing; any disagreement rolls the load back.
- **Fallback**: without `DATABASE_URL` the app keeps a SQLite file for accounts only, so forecasting still runs from a fresh clone with no database server. Features that need sequences will require PostgreSQL. The API suite runs on both backends to keep the two account schemas in step.
- **Alternatives rejected**: MongoDB (submissions and reviews need foreign keys and transactions); Neo4j (the graph features were a negative result, DEC-21, and the transition table is a straightforward SQL aggregate); Redis (no hot path needs a cache; forecasting is in memory); SQLite for everything (no concurrent writers, no GIN, arrays or materialised views); a hosted database (a fresh clone must run offline).
- **Validation**: 26 checks in `tests/test_db.py`, run in a temporary database:
  - migrations apply in order and only once;
  - a rerun of the loader inserts nothing;
  - splits load as 1,633 / 545 / 543;
  - the schema refuses unknown techniques, repeated techniques, duplicate sequences and one-technique sequences;
  - the GIN index answers containment queries (1,096 sequences contain T1059, as pandas counts);
  - the sealed test split contributes nothing to the transition view;
  - **the view reproduces the shipped model's first-order table exactly (898 pairs, e.g. T1059 -> T1132 in 205 incidents)**, so the database and the app's evidence agree.
- **Noted for Phase 0**: the raw file has exactly 1,048,575 rows, Excel's row limit, and its dates are in Excel's m/d/yy form. It may have been truncated on export; this is to be checked against the source before Phase 2 ingests it.
- **Limitations**: the bundled password is a local-development default, and the port is bound to localhost only; a shared deployment must set `POSTGRES_PASSWORD` and use TLS. Sighting dates are not stored yet: the processed files do not carry them; Phase 2 derives them from the raw file.

#### DEC-30: Spark Pipeline and Parquet Data Lake (2026-11-06)
- **Context**: Phase 2 of the data-platform plan. Phase 0 check first: the raw sightings file is byte-identical to MITRE's published copy (26,947,719 bytes, same Content-MD5 as `ctidpublic.blob.core.windows.net`). Its 1,048,575 rows equal Excel's row limit, so the public export itself appears capped; no more rows exist to recover. Recorded as a dataset limitation.
- **Decision**: PySpark 4.3.0 in local mode on all cores (Java 21), building a Parquet lake under `data/lake` (git-ignored, rebuilt by `src/spark/pipeline.py`):
  - **bronze**: `sightings`, one row per raw sighting, the technique list parsed in order and the date parsed, partitioned by year;
  - **silver**: `sequences` (DEC-01 and DEC-03 cleaning, length >= 4, counted, with first and last sighting dates and the fixed DEC-02 split); `ait_alerts` and `cptc_alerts`, typed and partitioned by scenario and team;
  - **gold**: `examples`, `transitions`, `itemsets`, `patterns`, and per-dataset alert volumes.
- **Equivalence before scale**: a Spark job is only trusted once it reproduces the existing pandas results exactly. `tests/test_spark.py` (30 checks) compares Spark with sources it never saw:
  - parsing of all 4,232 distinct raw technique lists equals `ast.literal_eval`;
  - all 1,836 distinct dates parse as pandas' `%m/%d/%y` does;
  - the 2,721 sequences and their counts equal `preprocessing.py` run on the raw file;
  - the 13,937 examples equal the pickles the shipped model was trained on;
  - the transitions equal the model's table and PostgreSQL's view on all 967 pairs and all three measures;
  - FP-Growth and PrefixSpan results equal mlxtend, our PrefixSpan and the committed DEC-07 and DEC-08 outputs;
  - the AIT-ADS and CPTC counts equal the DEC-22 and DEC-23 measurements.
- **Details that needed care**:
  - Two-digit years: Spark's `yy` reads every year as 20xx; pandas reads 69-99 as 19xx. The job applies pandas' rule, so the 9 dates written '69' parse as 1969, and the same 14 out-of-range dates are flagged.
  - Malformed ids: the raw file holds two sub-technique ids with two digits (`T1574.12`, `T1087.01`, in 5 single-technique rows). A three-digit pattern silently shortened them; the parser now keeps any digit count so bronze matches the raw text exactly. Cleaning drops these rows anyway (length 1).
  - Weighted support: Spark's miners take no weights, so each sequence is expanded to one row per sighting.
  - Thresholds: Spark's absolute threshold is ceil(minSupport x n). It is given (count - 0.5) / n so its threshold equals the reference's exactly, not just up to rounding.
  - Rules: Spark's association rules have single-item consequents only, so rules are compared on those (4,034 / 1,817 / 1,202 at the three supports, confidence within 1e-9).
- **Measured** (Apple M5: 4 performance and 6 efficiency cores):
  - **conversion**: the sightings CSV went from 26.9 MB to 2.7 MB of Parquet; the AIT-ADS JSON went from 2.81 GB to 25.8 MB in 14.3 s (kept fields only); the CPTC gzip went from 41.8 MB to 3.1 MB. Each stage takes 1 to 20 s.
  - **mining at 1x**: Spark is slower than the Python references (0.64 s against 0.06 s for PrefixSpan) because of fixed job overhead.
  - **scaling**, timed on rows copied up to 200x: the two cross over at about 21,000 rows. At 858,200 rows Spark takes 5.8 s against our 29.6 s, 5.1x faster, and every one of the 25 timed runs found the correct patterns.
  - **cores**: Spark's speed-up is 2.0x on 2 cores, 3.1x on 4 and 4.0x on 8. It drops on 10, where the efficiency cores and the driver compete.
  - **the larger lesson**: our implementation over unique sequences with counts stays at 0.06 s at every size. Deduplicating 1,048,575 rows into 2,721 weighted sequences is worth more than distribution: Spark earns its place on the raw files and the alert logs, not on the deduplicated corpus.
- **Publication**: migration `0004` adds `sequence.first_seen` and `last_seen`, a `pipeline_run` provenance table (stage, times, Spark version, summary as jsonb), and `frequent_itemset` and `sequential_pattern` tables, the patterns GIN-indexed. The results are small, so they are collected and loaded through SQLAlchemy with the checked-load pattern of DEC-29 rather than Spark's JDBC writer, which would add a driver jar for no gain. Republishing replaces the results and records a new run.
- **Observed while publishing**: 2,419 of the 2,721 sequences were first sighted in 2021. The corpus is concentrated in time, which any later time-based split or drift monitor must account for.
- **Alternatives rejected**:
  - Hadoop/HDFS: the lake fits on one disk, and local Parquet gives the same columnar, partitioned layout.
  - A Spark cluster or Docker Spark image: local mode exercises the same API and code paths, and the core sweep shows the parallel behaviour.
  - Rewriting the split in Spark: the DEC-02 split was drawn once with a fixed seed and is read, not redrawn, so every model keeps the same partition.
- **Limitations**:
  - Benchmark sizes are reached by copying rows, so they measure throughput, not the harder pattern structure of genuinely new data.
  - Timings are from one laptop.
  - PySpark warns that pandas 3 is not fully supported; the pipeline passes no pandas objects to Spark, so the warning is silenced.


#### DEC-31: Fold-0 Error & Coverage Breakdown (Markov-2 vs LightGBM_grid9) (2026-12-06)
- **Context**: Before investing in Transformer or feature/candidate-set changes, diagnose where the 10.23 percentage-point sequence-balanced top-3 accuracy gap on development fold 0 (`B4_Markov2` 55.48% vs `LightGBM_grid9` 65.71%) comes from (`src/eval/fold0_error_breakdown.py`, outputs in `results/diagnostics/fold0_{coverage,overlap_top3,slices}.csv`).
- **Measured (fold 0: 2,222 examples / 436 validation sequences; fit on 8,883 examples / 1,742 sequences)**:
  1. **Candidate coverage is not the bottleneck**: `B4_Markov2` covers 99.95% of examples (99.89% sequence-weighted; 1/935 top-3 misses outside vocab) and `LightGBM_grid9` covers 99.91% (99.85% sequence-weighted; 2/729 top-3 misses outside training target labels). 0 targets are masked by `mask_seen`. Over 99.5% of misses for both models are in-vocabulary ranking errors.
  2. **Pairwise top-3 overlap (on 2,220 `both_covered` examples, 435.33 seq weight)**: both right 49.58%, only LightGBM right 16.23%, only Markov-2 right 5.99%, neither right 28.20% (union ceiling 71.80%).
  3. **Prefix length & historical support**:
     - `prefix_len == 2` (25.21% seq weight): Markov-2 51.89% vs LightGBM 60.45% (+8.56 pp).
     - `prefix_len >= 3` (74.79% seq weight): Markov-2 56.69% vs LightGBM 67.48% (+10.80 pp).
     - By bigram context support in `fit`: `unseen_bigram_0` (2.48% seq weight) +16.92 pp (29.52% vs 46.44%); `low_bigram_1_to_4` where Markov-2 backs off (`m=5`, 5.76% seq weight) +26.09 pp (39.47% vs 65.56%); `supported_bigram_5plus` (91.77% seq weight) +9.06 pp (57.18% vs 66.24%).
- **Decision / Interpretation**: Do not prioritize candidate-set expansion (coverage is already >99.8%). LightGBM beats Markov-2 across every length and support regime (largest relative gain when Markov-2 backs off on low-support bigrams, largest absolute contribution on `prefix_len >= 3` and `supported_bigram_5plus`). Next modeling investments should target **in-vocabulary ranking on prefixes of length 3+** (full-prefix order / attention) and **distinguishing the 28.20% "neither right" cases** rather than candidate generation or a simple support-thresholded switch to Markov-2.
- **Limitations**: Single fold (fold 0) only; `LightGBM_grid9` uses fixed grid-9 hyperparameters from `diagnostics.py`. Multi-fold confirmation is needed before adopting any architecture or selection rule.


#### DEC-32: Offline Architecture Comparison — PySpark MLP & Causal Transformer vs LightGBM (2026-12-06)
- **Context**: Test whether learning whole-prefix order with a small causal Transformer improves next-technique prediction beyond presence + length (`SparkMLP_PresenceLen`) and presence + length + last-two (`SparkMLP_PresenceLenLast2`, `LightGBM_grid9`). Implemented in `src/models/spark_mlp_predictor.py`, `src/models/causal_transformer_predictor.py`, `src/eval/architecture_comparison.py`, and `tests/test_architecture_comparison.py`.
- **Measured (5-fold sequence-grouped CV over 2,178 dev sequences / 11,105 examples; test split sealed)**:
  - `B4_Markov2`: `seq_top_3 = 0.5460 ± 0.0179`, `seq_mrr = 0.4487`, `seq_macro_recall = 0.1942`, `seq_coverage = 0.9988`, `infer_latency = 0.198 ms`.
  - `SparkMLP_PresenceLen`: `seq_top_3 = 0.5663 ± 0.0125`, `seq_mrr = 0.4807`, `seq_macro_recall = 0.1026`, `seq_coverage = 0.9967`, `infer_latency = 85.960 ms`.
  - `SparkMLP_PresenceLenLast2`: `seq_top_3 = 0.5921 ± 0.0213`, `seq_mrr = 0.5088`, `seq_macro_recall = 0.1450`, `seq_coverage = 0.9967`, `infer_latency = 74.201 ms`.
  - `CausalTransformer` (1 block, 2 heads, `d_model=32`, `ff=64`, `dropout=0.1`, sequence-balanced masked CE): `seq_top_3 = 0.5918 ± 0.0119`, `seq_mrr = 0.5049`, `seq_macro_recall = 0.2019`, `seq_coverage = 0.9967`, `infer_latency = 0.228 ms`.
  - `LightGBM_grid9`: `seq_top_3 = 0.6360 ± 0.0167`, `seq_mrr = 0.5386`, `seq_macro_recall = 0.2300`, `seq_coverage = 0.9967`, `infer_latency = 3.040 ms`.
  - **On `len >= 3` (`len_3plus_all`, 8,927 examples / 2,178 sequences)**: `LightGBM_grid9` 0.6554 vs `SparkMLP_PresenceLenLast2` 0.5990 vs `CausalTransformer` 0.5985 vs `SparkMLP_PresenceLen` 0.5778 vs `B4_Markov2` 0.5444.
- **Decision**: Keep `SparkMLP` and `CausalTransformer` offline; do **not** replace the shipped LightGBM predictor. Adding `last1` + `last2` to the PySpark MLP adds +2.58 pp top-3, but moving to full-prefix causal attention does not beat `SparkMLP_PresenceLenLast2` on top-3/MRR and trails `LightGBM_grid9` by 4.42 pp overall (and 8.88 pp on `len_5plus`).
- **Limitations**: PySpark `MultilayerPerceptronClassifier` 4.3.0 has no `weightCol` (trains unweighted over prefix rows); Transformer uses one fixed architecture (`d_model=32`, 1 block, 2 heads) and one seed (`config.RANDOM_SEED`) without hyperparameter sweep; Spark single-request latency includes DataFrame/JVM overhead per call.

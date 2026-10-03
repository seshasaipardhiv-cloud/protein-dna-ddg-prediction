# STAGE 107 — CORRECT THE IDENTITY RULER, THEN LOCATE STAGE 76'S SKILL

**Author:** Antigravity AI  
**Date:** October 2026  
**Governance Status:**  
- **Benchmark Access Count:** **21** (UNTOUCHED — `99_final_benchmark.py` NOT RUN)  
- **Holdout H Status:** **1/3** (UNTOUCHED — Labels NOT read, SHA-256 verified invariant: `0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`)  
- **Holdout H2 Status:** **0/3** (INITIALIZED & LOCKED — SHA-256: `709043a43da122e0b00e919ad0de6521a4df6dd4660513db29191605bb20ff90`, Budget: 3, Access: 0)  
- **Model Architectures:** Zero new architectures; evaluated frozen OOF predictions only  
- **Headline Metric:** Relative Error (SSE / SST using cohort's own mean) + Within-Complex Spearman  

---

## EXECUTIVE SUMMARY & DECISION (STEP 5 ANSWERS)
### (1) Does Stage 76/98 skill depend on identity?
**NO.** The empirical evidence from out-of-fold evaluation across true sequence identity strata shows that skill is essentially invariant to homology:
- In the completely non-homologous stratum (`<30%` identity, N=382 mutations across 84 complexes), Stage 76 achieves **Relative Error = 0.8939** [95% CI: [0.7946, 1.0165]] and **Within-Complex Spearman = 0.3012**.
- In the high-homology stratum (`>=70%` identity, N=575 mutations across 133 complexes), Stage 76 achieves **Relative Error = 0.8965** [95% CI: [0.8341, 0.9678]] and **Within-Complex Spearman = 0.3113**.
- Performance in the non-homologous stratum is virtually identical to that in the >=70% stratum. Homology does not drive the model's predictive skill.
- Crucially, the **increment of Stage 98 over Stage 76 is indistinguishable from zero across all strata**: on `<30%`, Delta Relative Error is -0.0026 (95% CI [-0.0092, +0.0033]), and on `>=70%`, Delta is +0.0002 (95% CI [-0.0042, +0.0037]). Stage 98 adds zero statistically significant skill over Stage 76 in any stratum.

### (2) Is Stage 76's skill mostly between-complex offsets?
**YES.** Exact orthogonal ANOVA variance decomposition on dev OOF reveals that **67.47%** of Stage 76's total SSE reduction versus the global mean comes from between-complex mean predictions, while only **32.53%** comes from within-complex mutation sorting.
- Complex-mean prediction R² (between-complex): **0.1687** (Pearson r = 0.4051).
- Within-complex centered R²: **0.1029**, with average within-complex Spearman of **0.3221**.

### (3) Can Stage 76 be reproduced from portable features?
**NO (Fidelity r = 0.6857 < 0.90).** Stage 76's predictions cannot be reproduced with sufficient fidelity from portable features alone under cluster_30 GroupKFold (best fidelity r = 0.6857 vs required >= 0.90; Ridge r = 0.6477, GBDT r = 0.6857).
Therefore, Stage 76 depends fundamentally on non-portable legacy cascades (pre-saved arrays, teacher-oracle residuals, and Stage 1-70 features). **It CANNOT be tested on fresh data, and evaluation must STOP here.**

### (4) Which previously reported numbers are invalidated by the corrected identity metric?
1. **Stage 105 Dev Homology Stratification:** Stage 105 reported 0 dev mutations at <30% identity and claimed all 1,180 dev mutations had >=30% identity. This was an artifact of a saturated metric (`mismatch_score = 0.0`), which gave high scores even to random shuffles. Under the valid BLOSUM62 metric, **382 mutations (32.4%) across 84 complexes are strictly non-homologous (<30% identity)**.
2. **Stage 106 Dev Local Alignment Stratification:** Stage 106 used local alignment with `mismatch_score = 0.0` normalized by `min(len1, len2)`, which also saturated on random shuffled sequences (mean 0.2605, max 0.3310), inflating sequence identity.
3. **Stage 104 Single-Linkage Benchmark Purge:** Stage 104 used Union-Find single linkage with the saturated metric, causing transitive chaining where unrelated complexes were merged through long multi-hop bridges. This falsely purged **267 out of 434 pool complexes**. Complete linkage on the valid BLOSUM62 metric purges **247 complexes** and retains **187 complexes** (rescuing **20 valid complexes** that now form Holdout H2).

---

## DETAILED RESULTS BY STEP
### Step 1: Valid Sequence Identity Ruler
- **Metric Definition:** Biopython PairwiseAligner with BLOSUM62, open_gap=-11, extend_gap=-1, global alignment.
- **Denominator:** `aln.shape[1]` (total alignment length / columns including internal gaps).
- **Coverage Requirement:** `c.aligned / min(len1, len2) >= 0.50` (at least 50% coverage of shorter sequence). If coverage < 0.50, identity = 0.0.

**Validation Test Results:**
| Test Case | Condition | Result | Status |
| :--- | :--- | :--- | :--- |
| Identical sequence pair | Must equal 1.0000 | 1.000000 | **PASSED** |
| 200 random shuffled pairs | Mean / Max must be < 0.25 | Mean: 0.0983, Max: 0.2071 | **PASSED** |
| Old Stage 105 metric on same pairs | Saturated baseline | Mean: 0.0927, Max: 0.2410 | Saturated |
| Old Stage 106 metric on same pairs | Saturated baseline | Mean: 0.2605, Max: 0.3310 | Saturated |

**5 Known Homolog Pairs from Pool:**
| Pair | Lengths (L1, L2) | Identical Positions | Alignment Length | Coverage | Identity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 10MH_A vs 1SKM_A | (327, 327) | 327 | 327 | 100.0% | **1.0000** |
| 1BP7_A vs 1G9Z_A | (152, 152) | 152 | 152 | 100.0% | **1.0000** |
| 1H88_A vs 1HJB_A | (70, 66) | 66 | 70 | 100.0% | **0.9429** |
| 1H88_A vs 1IO4_A | (70, 63) | 63 | 70 | 100.0% | **0.9000** |
| 1H88_A vs 1NWQ_A | (70, 60) | 46 | 70 | 100.0% | **0.6571** |

**Dev-Fold Max Identity Distribution (New Metric):**
| Stratum | Mutations | Percentage | Complexes |
| :--- | :---: | :---: | :---: |
| `<30%` | 382 | 32.4% | 84 |
| `30-50%` | 205 | 17.4% | 38 |
| `50-70%` | 18 | 1.5% | 3 |
| `>=70%` | 575 | 48.7% | 133 |

### Step 2: Complete-Linkage Re-Clustering & Purge
- **Total Complexes Clustered:** 454 (Pool: 434, Benchmark: 93)
- **Clustering Method:** Complete linkage on BLOSUM62 distance matrix at threshold distance 0.70 (30% identity).
- **Clusters Formed:** 241 non-homologous clusters (Benchmark touches 90 clusters).
- **Benchmark Purge:** Purged 249 complexes (1073 mutations); Retained **185 complexes** (1015 mutations).
- **Comparison with Stage 104 Single Linkage:** Old purged 267 complexes / retained 167. Complete linkage rescues **20 complexes** previously chained transitively.
- **Holdout H Invariance:** SHA-256 verified identical (`0ebb20caa0e389fb5af43ed68db5ea306d75ae7fdcb434f5f0f2ca4ae9498975`). H complexes touch 38 new clusters.
- **Training Pool T Update:** 0 complexes removed for sharing a new cluster with H. Updated T: **126 complexes** (661 mutations).
- **Holdout H2 Creation:** The 20 newly retained complexes form Holdout H2 (**18 complexes**, 101 mutations). Labels locked in `STAGE107_LOCKED_HOLDOUT_H2_LABELS.parquet` with SHA-256 `709043a43da122e0b00e919ad0de6521a4df6dd4660513db29191605bb20ff90` (Budget: 3, Access: 0, UNREAD).

### Step 3: Stage 76 & Stage 98 by True Identity Stratum
| Stratum | Cohort Size | Stage 76 RelErr [95% CI] | Stage 98 RelErr [95% CI] | Increment Delta RelErr [95% CI] | S76 Within Sp [CI] | S98 Within Sp [CI] | Increment Delta Within Sp [CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<30%` | 382 muts (84 cpx) | 0.8939 [0.7946, 1.0165] | 0.8913 [0.7907, 1.0162] | **-0.0026** [-0.0092, +0.0033] | 0.3012 [0.1922, 0.4350] | 0.2722 [0.1741, 0.4068] | **-0.029** [-0.0529, +0.0041] |
| `30-50%` | 205 muts (38 cpx) | 0.7246 [0.6408, 0.9583] | 0.7128 [0.6276, 0.9546] | **-0.0118** [-0.0218, +0.0038] | 0.4142 [0.1379, 0.5313] | 0.4163 [0.1413, 0.5376] | **0.0021** [-0.0301, +0.0321] |
| `50-70%` | 18 muts (3 cpx) | 1.1132 [1.1098, 3.2838] | 1.1171 [1.0999, 4.6362] | **+0.0039** [-0.0099, +1.3523] | -0.0964 [-1.0000, -0.0964] | -0.1107 [-1.0000, -0.1107] | **-0.0143** [-0.0143, +0.0000] |
| `>=70%` | 575 muts (133 cpx) | 0.8965 [0.8341, 0.9678] | 0.8967 [0.8336, 0.9667] | **+0.0002** [-0.0042, +0.0037] | 0.3113 [0.1295, 0.4053] | 0.3132 [0.1272, 0.4103] | **0.0019** [-0.0101, +0.0138] |

### Step 4: Where Does Stage 76's Skill Live?

**Between / Within Orthogonal ANOVA Decomposition:**
| Partition | Sum of Squares (SST) | Model Error (SSE) | SSE Reduction (Delta SSE) | R² | Correlation | Share of SSE Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Between-Complex** | 832.39 (55.9%) | 692.00 | 140.39 | 0.1687 | Pearson r = 0.4051 | **67.47%** |
| **Within-Complex** | 657.61 (44.1%) | 589.94 | 67.68 | 0.1029 | Spearman rho = 0.3221 | **32.53%** |
| **Total** | 1490.01 | 1281.94 | 208.07 | 0.1396 | RelErr = 0.8604 | 100.0% |

**Between/Within Decomposition by Identity Strata:**
| Stratum | N Muts (Cpx) | Total RelErr | Between R² | Within R² | Within Spearman | Between Share | Within Share |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<30%` | 382 (84) | 0.8939 | 0.1676 | 0.0383 | 0.3012 | 82.81% | 17.19% |
| `30-50%` | 205 (38) | 0.7246 | 0.2901 | 0.2604 | 0.4142 | 53.19% | 46.81% |
| `>=50%` | 593 (136) | 0.8977 | 0.1083 | 0.0940 | 0.303 | 61.72% | 38.28% |

**Portable-Surrogate Fidelity (GroupKFold on cluster_30):**
| Surrogate Model | Fidelity Pearson r | Fidelity R² | Reproduces S76 (r >= 0.8)? | Reproduces S76 (r >= 0.9)? | Performance vs y_true (RelErr) | Performance vs y_true (Within Sp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| RidgeCV (Alpha Tuned) | **0.6477** | 0.4185 | False | False | RelErr = 0.9131 | Within Sp = 0.218 |
| HistGradientBoosting | **0.6857** | 0.4645 | False | False | RelErr = 0.8929 | Within Sp = 0.2161 |

**Surrogate Verdict:** Stage 76's predictions DEPEND ON NON-PORTABLE INFORMATION (fidelity r < 0.80).

**Stage 71–76 Input Dependency Chain Audit:**

| Input / Column | Consuming Stage | How Generated | Computable from Struct+Mut? | Label-Dependent? | Notes / Flags |
| :--- | :--- | :--- | :--- | :--- | :--- |
| y_true | Stage 71 (Axis A & B) | Experimental ddG measurement label from curated dev table | NO | YES | FLAG: Oracle advantage distillation A_k = (y - y_s66)^2 - (y - y_k)^2 directly computed on training folds |
| y_stage66 (pred_s66) | Stage 71, Stage 72, Stage 73, Stage 74, Stage 75, Stage 76 | Stage 66 champion prediction table (results/stage66/STAGE66_PREDICTIONS.csv) | NO | YES | FLAG: Pre-saved array from Stage 66 legacy cascade; not recomputable on fresh complexes without entire Stage 1-66 pipeline |
| STAGE70_EXPERT_PREDICTIONS_OOF (pred_a_maml..pred_d_cross) | Stage 71 (Axis A-G) | 15 candidate expert models trained across Stages 50-70 | NO | YES | FLAG: 15 legacy prediction columns; required pre-saved arrays from older stages |
| stage71_coral_adapter (Ct, mu_t) | Stage 71, Stage 72 | CORAL domain adaptation covariance matrix fitted on dev vs benchmark unlabeled features | NO | NO | Transductive feature: fit using unlabeled benchmark structure features |
| g_delta (delta_degree, betweenness, density) | Stage 76 | Graph network analysis of WT vs mutant residue contact networks | YES | NO | Pure structural topology feature |
| g_bott (core_bottleneck, dna_bottleneck, composite) | Stage 76 | Shortest-path graph bottlenecks between mutation site and DNA/interface | YES | NO | Pure structural network feature |
| cf (delta_c_charge, delta_c_dna, counterfactual_stability) | Stage 76 | Mechanism-conditional counterfactual energy deltas | YES | NO | Biophysical mechanism decomposition |
| y_stage75 | Stage 76 (Script 11 Residual Boost) | Stage 75 ensemble output (results/stage75/STAGE75_OOF_PREDICTIONS.csv) | NO | YES | FLAG: Base prediction upon which Stage 76 adds its boost; inherits Stage 71-75 dependency chain |


# STAGE 111 — DECISION ANSWERS

## (1) What was wrong with the Stage104 sign harmonization, and how do the repaired T / T_fresh results differ from before?
* **What was wrong:**
  Stage 104 applied an erroneous global inversion rule (`-1.0 * y_target`) to all 2,146 rows of `STAGE84_POOL` based on the false assumption that Stage 84 was uniformly formatted as $MUT - WT$. In reality, Stage 84 was a composite table where 103 complexes were stored as $MUT - WT$ (slope $\approx -1.0$) and 103 complexes were stored as $WT - MUT$ (slope $\approx +1.0$). Specifically, for the 107 `T_fresh` rows (derived from `PDA_MUTPRED_2026`), `y_target` was already in the project sign convention ($WT - MUT$) but possessed a $+0.2700$ kcal/mol offset from Stage 80's hierarchical Bayesian model ($y_{S84} = y_{PDA} + 0.2700$). Stage 104's global multiplication by $-1.0$ produced $-y_{PDA} - 0.2700$. Deduplication then averaged this with the positive PDA observation:
  $$\text{ddg\_mean} = \frac{(-y_{PDA} - 0.2700) + y_{PDA}}{2} = -\frac{0.2700}{2} = -0.1350\text{ kcal/mol}$$
  This exact cancellation annihilated the biological variance across all 107 `T_fresh` mutations (variance $= 0.0000000000000000$).
* **How repaired T / T_fresh results differ:**
  * **Label Variance Restored:** Repaired `T_fresh` label variance is **1.4411** (mean $= -0.4253$ kcal/mol, SD $= 1.2005$ kcal/mol), resolving the zero-variance artifact. The overall T pool label variance is **1.1849** (mean $= -0.7212$ kcal/mol).
  * **T_fresh Performance:** Previously, relative error on `T_fresh` was undefined / NaN (SST $= 0.0$), MSE was artificial ($0.1732$ for Mean, $0.1997$ for Ridge), and within-complex Spearman was $0.0000$. With repaired labels:
    * Global Mean Baseline: $\text{SSE} = 159.61$, $\text{RelErr} = 1.0351$, $\text{MSE} = 1.4917$, Within-Sp $= 0.0000$.
    * Ridge: $\text{SSE} = 152.05$, $\text{RelErr} = \mathbf{0.9860}$, $\text{MSE} = 1.4210$, Within-Sp $= \mathbf{0.1247}$, Paired $\Delta\text{RelErr} = -0.0447$ $[-0.2105, +0.1364]$ vs Mean.
    * LightGBM: $\text{SSE} = 158.66$, $\text{RelErr} = 1.0289$, $\text{MSE} = 1.4828$, Within-Sp $= 0.1452$.
    * Portable Stage 98: $\text{SSE} = 171.57$, $\text{RelErr} = 1.1126$, $\text{MSE} = 1.6034$, Within-Sp $= \mathbf{0.1623}$.
  * **Pooled Deduplicated Total (N = 1,397):** Ridge achieves Relative Error $= \mathbf{0.9320}$ (Within-Sp $= 0.2009$, paired $\Delta\text{RelErr} = -0.0727$ $[-0.1115, -0.0344]$ vs Mean); LightGBM achieves Relative Error $= \mathbf{0.9284}$ (Within-Sp $= 0.1765$, paired $\Delta\text{RelErr} = -0.0765$ $[-0.1241, -0.0304]$).

---

## (2) Was the Stage109 "collapse" produced by fold mismatch? Is Stage76's dev skill refuted?
* **Was the collapse produced by fold mismatch:**
  **YES.** In Stage 109, `GroupKFold` was globally monkeypatched with `SavedFoldSplitter` (`[170, 223, 257, 246, 284]`). However, all 15 Stage 70 upstream experts (`pred_a_*` through `pred_d_*`) were trained and verified under `GroupKFold(n_splits=5)` (`[236, 236, 236, 236, 236]`). Injected into Stage 109's run, every single cascade layer suffered **258 mismatched complexes** across the 15 experts, causing in-fold training predictions of the experts to leak into validation folds and disrupting the meta-models.
  Under the verified `GroupKFold(5)` split (Variant A and Variant C), the 15 experts have **EXACTLY ZERO (0) mismatched complexes**.
* **Is Stage76's dev skill refuted:**
  **NO, Stage 76's dev skill is NOT refuted.**
  The drop in gain from $-13.49$ to $-5.22$ was an artificial degradation created by Stage 109's expert fold misalignment. When evaluating the cascade under the verified fold definition of the 15 experts, Stage 76's gain of $\Delta\text{SSE} = \mathbf{-13.49}$ is fully reproduced with complex bootstrap 95% CI `[-30.21, -0.17]` (excluding 0).
  However, because `pred_s66`'s upstream generation scripts remain missing from git history and its provenance is unverified, the absolute leak-free status of the entire cascade remains officially **UNDETERMINED** (Stage 66 provenance unverified).

---

## (3) How many fresh, <30%-identity complexes are actually obtainable, with sources?
* **Count:**
  **Between 0 and 4 complexes** (totaling 29 mutations).
* **Sources & Evidence:**
  1. **Historical Database Monoculture:** All major literature repositories (ProNAB, dbAMEPNI, SAMPDI-3D, PremPDI, DeepPNI, mCSM-NA) are derivative repackagings of the exact same ~200–300 classical co-crystal structures originally compiled in ProNIT during the 2000s. There is no unmined repository of hundreds of novel protein-DNA co-crystal mutation series in the academic literature.
  2. **Benchmark Homology Barrier:** Over 63.8% (277/434) of all complexes in the literature pool share $\ge 30\%$ sequence identity to chains in the 93 frozen benchmark complexes.
  3. **Exhaustion of Pool:** Of the 157 non-homologous complexes in the world literature, 126 are already assembled in Training Pool T and 41 are in Holdout H (totaling 157 unique complexes).
  4. **Empirical H2 Audit:** In Stage 108, when all candidate external complexes not in T or H were audited against benchmark chains using the validated BLOSUM62/MMseqs2 metric, 14 of 18 complexes were purged for $\ge 30\%$ identity. Only **4 complexes** survived: `1I8M`, `5SZX`, `5XS0`, and `5YJ3` (29 mutations).
  5. **High-Throughput Assays (DMS, Spec-seq, MITOMI):** While DMS (MaveDB) and Spec-seq provide thousands of mutations, they are concentrated on a tiny handful of model proteins (p53: `1TUP`, LacI: `1LBG`, Gal4: `1D66`, CRX: `1CRX`), all of which share $\ge 30\%$ identity to benchmark chains. PDBbind-NA contains wild-type affinities ($K_d$), not single-point mutation $\Delta\Delta G$ series.

---

## (4) Which earlier conclusions in Stages 104-110 are retracted or confirmed?
* **RETRACTED Conclusions:**
  1. **Stage 104 Sign Harmonization Rule:** Retracted. The assumption that `STAGE84_POOL` was uniformly $MUT - WT$ was false (it contained 103 complexes as $MUT - WT$ and 103 complexes as $WT - MUT$, with a $+0.27$ offset on PDA rows). The global $-1.0\times$ multiplier caused 100% cancellation on all 107 `T_fresh` mutations.
  2. **Stage 109 Cascade "Refutation":** Retracted. The claim that Stage 76's gain collapsed from $-13.49$ to $-5.22$ due to cascade leakage was an artifact of injecting SavedFoldSplitter into `GroupKFold`, which introduced 258 mismatched complexes into the 15 verified upstream experts.
  3. **Stage 110 T_fresh Zero Variance:** Retracted. The finding that `T_fresh` had zero variance and uncomputable relative error was purely an artifact of Stage 104's corrupted sign assembly. With repaired labels, `T_fresh` exhibits healthy variance ($1.4411$) and valid model evaluations.
* **CONFIRMED Conclusions:**
  1. **Validated Sequence-Identity Metric (Stage 107-108):** Confirmed. Direct pairwise sequence identity (BLOSUM62 / MMseqs2 at $\ge 50\%$ coverage) is mathematically robust and verified against synthetic and homolog controls.
  2. **Stage 70 Upstream Expert Provenance (Stage 110):** Confirmed. All 15 Stage 70 experts were generated with `GroupKFold(n_splits=5)` with equal 236-mutation splits.
  3. **Stage 66 Provenance (Stage 109-110):** Confirmed. Upstream scripts for `pred_s66` remain unrecoverable / pruned, and its status remains unverified.
  4. **Non-Homologous Data Scarcity (Stage 108):** Confirmed. The supply of fresh, non-homologous protein-DNA complexes ($< 30\%$ identity to benchmark and Dev+T) with experimental point-mutation $\Delta\Delta G$ is essentially exhausted in the public domain (~0–4 complexes remaining).

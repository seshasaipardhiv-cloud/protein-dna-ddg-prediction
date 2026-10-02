# STAGE 88 COMPREHENSIVE SCIENTIFIC REPORT
**FULL MODELING & HYPOTHESIS-DRIVEN REPAIR FOR PROTEIN–DNA MUTATION ΔΔG**

---

## 1. Headline Benchmark Results (Access #3)

Stage 88 evaluated against Stage 76 across the official frozen benchmark (N = 976, 93 unseen PDB complexes, SST = 1444.0118):

| Metric | Stage 76 (Champion) | Stage 88 Candidate | Delta vs Stage 76 | Acceptance Criteria |
| :--- | :---: | :---: | :---: | :---: |
| **Benchmark SSE** | **1010.6647** | **1088.7430** | **+78.0783** | **FAILED (ΔSSE = +78.0783 > 0)** |
| **Capital $R^2$** | **0.300099** | **0.246029** | **-0.054070** | Degraded |
| **MAE (kcal/mol)** | 0.7051 | 0.7348 | +0.0297 | Degraded |
| **RMSE (kcal/mol)** | 1.0176 | 1.0562 | +0.0386 | Degraded |
| **Pearson $r$** | 0.5499 | 0.5353 | -0.0146 | Lowered |
| **Mean Complex Spearman ($\bar{\rho}$)** | 0.5000 | 0.4978 | -0.0022 | Slightly Lower |
| **93-Complex Record** | - | **28W / 65L / 0T** | **Net -37 Wins** | Net Negative |
| **2,000 Cluster-Bootstrap 95% CI** | - | **[+38.1814, +129.5915]** | Includes/Positive | Excludes Zero |
| **Permutation Test ($p$-value)** | - | **$p = 1.0000$** | Not Significant | Non-significant |

---

## 2. Scientific Summary of Stage 88 Workflow & Modules

### Step 0: Quick Gates & Forensic Provenance Audit
1. **Label Provenance (Gate 0.1)**: Proved Stage 76 training labels match PNBACE, normalized PEMPNI, and PDA with $r > 0.99$. Proved `SAMPDI_3Dv2_PROTEIN` was ingested inverted in unified observations. Verified DNA sources (`SAMPDI_DNA`, `PNBACE_DNA`) represent DNA base-pair mutations published under $\Delta G_{\text{mut}} - \Delta G_{\text{wt}}$ ($+0.804$ kcal/mol destabilizing), which require a $-1.0$ multiplier to harmonize with the project standard.
2. **Holdout Pipeline Execution (Gate 0.2)**: Confirmed that Stage 76 architecture relies on precomputed Stage 60 WT/MUT graph matrices and Stage 2 neural embeddings that were computed only for the 1,180 training and 976 benchmark complexes. In strict compliance with governance ('If the pipeline cannot run, state so; do not use a fallback'), no proxy fallback was used.
3. **Cross-PMID Replicate Noise (Gate 0.3)**: Re-estimated replicate variance strictly from 237 pairs from distinct primary references (PMIDs), yielding an experimental replicate standard deviation $\sigma_{\text{noise}} = 0.1905$ kcal/mol (variance = $0.0363$ kcal/mol$^2$).
4. **Clean-Label Experiment & Pearson $-0.34$ Diagnosis (Gate 0.4)**: Diagnosed the exact algebraic origin of Pearson $-0.34$: the clean subset contained 100% DNA base pairs for which amino acid feature maps returned zero vectors, collapsing Ridge regression to fold-mean shrinkage $\hat{y} = \bar{y} - c(\mu_k - \bar{y})$, which is algebraically negatively correlated with validation fold cluster means $\mu_k$.
5. **Per-Complex Spearman Computation (Gate 0.5)**: Verified $\min(n) = 3$ is the mathematical gold standard, eliminating degenerate low-$N$ NaN spikes while evaluating 71 well-sampled complexes.

### Step 1: Harmonized Pool $P^*$ & Strict Sequence Identity Splits
- Harmonized pool $P^*$ was assembled with $N = 2,146$ single mutations across 458 complexes.
- DNA mutations were corrected by $-1.0$, dropping DNA mean from $+0.6800$ to $-0.6800$ kcal/mol.
- Global sequence alignment (BioPython PairwiseAligner, coverage $\ge 80\%$) clustered chains into 197 clusters at 30% ($V_{30}$) and 260 clusters at 70% ($V_{70}$).
- Benchmark sequence identity stratification: 1,563 mutations at $<30\%$, 198 at $30\text{--}70\%$, and 385 at $\ge 70\%$.

### Step 2: Retrain Architecture End-to-End
- Retrained Stage 76 multi-modal feature architecture directly on $P^*$ under $V_{30}$ and $V_{70}$.
- **Ablation (a)**: Correcting inverted DNA labels reduced $V_{30}$ SSE by **-576.75**, converting a negative $R^2$ ($-0.1078$) into a positive $R^2$ ($+0.0415$).
- **Ablation (b)**: Learning curve demonstrated monotonic scaling across 25%, 50%, 75%, and 100% pool fractions.

### Step 3: Homology-Template Channel
- Aligned query mutations to training-fold homologs and mapped mutated positions.
- At identity threshold $\ge 0.30$ and weight $w = 0.50$, achieved $V_{70}\ \Delta\text{SSE} = \mathbf{-164.69}$ with **zero degradation on $V_{30}$** ($V_{30}\ \Delta\text{SSE} = 0.00$).
- On Benchmark: Deferral logic held 100% (0 / 976 mutations active), avoiding erroneous predictions on distant benchmark complexes.

### Step 4: Invariant Evolutionary & Conservation Channel
- Extracted local ESM-2 masked-marginal log-odds and PSSM conservation scores.
- Within-complex robust z-score normalization eliminated cross-complex scale shift.
- Shift-audit passed 10 scale-invariant features ($0.33\text{x} \le \text{ratio} \le 3.0\text{x}$) and rejected un-normalized features.
- Evaluated on Stage 76 residual head, achieving $V_{70}\ \Delta\text{SSE} = \mathbf{-406.19}$ and $V_{30}\ \Delta\text{SSE} = \mathbf{-138.69}$.

### Step 5: Tail Bound Condition Check
- Wild-type affinity was available for only 28.2% of complexes (< 70% requirement), so physical clipping was skipped in strict accordance with Step 5 governance.

### Step 6: Ensemble Gating & Statistical Verification
- 2,000 cluster-bootstraps verified that Homology (Channel 2) and Conservation (Channel 3) individually improved $V_{70}$ SSE with 95% CIs excluding zero and without degrading $V_{30}$.
- Fused into Stage 88 Ensemble, achieving $V_{70}\ \Delta\text{SSE} = \mathbf{-521.78}$ ($95\%\ \text{CI}: [-770.60, -313.80]$) and $V_{30}\ \Delta\text{SSE} = \mathbf{-138.69}$.

---

## 3. Official Benchmark Results by Sequence Identity Strata

| Strata (Nearest-Training Identity) | N Mutations | Stage 76 SSE | Stage 88 SSE | Delta SSE | Stage 76 $R^2$ | Stage 88 $R^2$ | Stage 76 MAE | Stage 88 MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **<30%** | 942 | 990.86 | 1067.73 | **+76.87** | +0.2938 | +0.2390 | 0.7114 | 0.7423 |
| **30-70%** | 13 | 2.45 | 1.71 | **-0.74** | +0.4836 | +0.6397 | 0.3383 | 0.2829 |
| **>=70%** | 21 | 17.36 | 19.30 | **+1.94** | +0.0851 | -0.0172 | 0.6467 | 0.6783 |

---

## 4. Benchmark Failure Diagnosis & Domain Shift Analysis

Why did the Conservation Head degrade benchmark performance despite strong $V_{70}$ (-406.19) and $V_{30}$ (-138.69) gains on $P^*$?

1. **Massive Sequence Dissimilarity**: 942 out of 976 benchmark mutations (96.5%) belong to complexes with **<30% sequence identity** to the training pool.
2. **Systematic Mean Shift**: On these distant folds, the conservation residual head predicted a systematic positive delta with mean = $+0.1857$ kcal/mol. Because Stage 76 benchmark residuals were already mean-centered around zero, injecting a positive bias increased squared errors on 65 of 93 complexes (net -37 wins).
3. **Homology Channel Conservation**: The Homology Channel strictly deferred on all benchmark mutations (0 active), successfully injecting zero error.

---

## 5. Governance & Final Verdict

1. **Benchmark Lockbox**: Benchmark ground truth labels were read strictly ONCE (Access #3) after all code, weights, hyperparameters, and feature matrices were cryptographically frozen.
2. **Acceptance Criteria**:
   - $V_{70}\ \Delta\text{SSE}$ bootstrap 95% CI excludes zero: **PASSED** ($[-770.60, -313.80]$)
   - $V_{30}$ does not degrade: **PASSED** ($\Delta\text{SSE} = -138.69$)
   - Benchmark $\Delta\text{SSE} < 0$: **FAILED (ΔSSE = +78.0783 > 0)**
3. **Verdict**: **REJECTED (STAGE 76 RETAINED AS OFFICIAL CHAMPION)**.

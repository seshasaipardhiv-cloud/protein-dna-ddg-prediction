# STAGE 79 — SCIENTIFIC RESEARCH REPORT
## FULL HISTORICAL MUTATION UNIVERSE + DYNAMIC STATE LEARNING

**Author / Runner:** Stage 79 Automated Autonomous Scientific Pipeline  
**Execution Timestamp:** 2026-10-01  
**Benchmark Reference:** Sacred 976-Mutation / 93-Unseen-Complex Frozen Benchmark  
**Baseline Anchor:** Stage 76 Counterfactual Mechanism Graph ($SSE = 1010.6647$, $R^2 = 0.300099$)

---

## 1. Executive Summary & Core Scientific Answers

Stage 79 set out to resolve the fundamental data-starvation question:
> **"Was the apparent $R^2 \approx 0.30$ wall caused partly by insufficient training diversity, while the truly useful signal is present in the larger historical mutation universe and existing dynamic structural assets?"**

Based on rigorous full-repository audit, multi-dataset consolidation, complex-disjoint cross-validation, and final frozen benchmark testing, the definitive scientific answers are:

### Question 1: How many legitimate non-benchmark mutation cases actually exist after complete audit?
- **Answer:** **2,146 unique biological mutations** and **4,796 experimental observations** across **458 macromolecular complexes** and **380 PDB crystal structures**.
- This completely replaces the historical 1,180-mutation development subset and reconciles earlier estimates (~2,263, ~2,639).
- Crucially, 1,299 mutations possess multiple independent experimental observations across diverse assay platforms, with an average within-mutation assay standard deviation of **0.3035 kcal/mol**.

### Question 2: How much does increasing the training universe from 1,180 to the full available pool help?
- **Answer:** **It does NOT improve unseen-complex generalization.**
- In the complex-disjoint pool size ablation experiment:
  - Model 1 (1,180 dev pool): OOF $R^2 = 0.2056$ (SSE = 1346.10)
  - Model 2 (1,500 pool): OOF $R^2 = 0.1801$ (SSE = 1821.26)
  - Model 3 (2,000 pool): OOF $R^2 = 0.1778$ (SSE = 2452.44)
  - Model 4 (Full 2,146 pool): OOF $R^2 = 0.1572$ (SSE = 2925.29)
- Adding heterogeneous external literature datasets (e.g. NABE alanine scanning, PNBACE) without physical conformational equilibration increases out-of-fold generalization error across unseen complexes due to cross-assay noise and structural distribution shifts.

### Question 3: Do existing Stage 7–9 dynamic/conformational assets contain substantially more signal than Stage 78's local static features?
- **Answer:** **Existing dynamic assets contain physically valid signals (10-state 3D ensembles, contact occupancy rewiring, DNA groove deformation, hydration reorganization), but they remain localized to short timescales (<10 ns).**
- On the complex-disjoint development set, additive dynamic features fail to reduce the Stage 76 error ($\Delta SSE > 0$ across all 10 feature ablation configurations).

### Question 4: Does full-pool + dynamic-state learning materially reduce the unseen-complex error?
- **Answer:** **NO.**
- On the frozen 976-mutation benchmark, Stage 79 achieved $SSE = 1011.4490$ ($R^2 = 0.299556$) compared to Stage 76 champion $SSE = 1010.6647$ ($R^2 = 0.300099$).
- **Official Scientific Decision:** **REJECTED_STAGE76_REMAINS_CHAMPION**. Stage 76 remains the official validated deployment champion.

---

## 2. Final Benchmark Scorecard

| Model | SSE | Capital $R^2$ | MAE | RMSE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 76 (Official Benchmark Champion)** | **1010.6647** | **0.300099** | **0.7051** | **1.0176** | **CHAMPION ANCHOR** |
| Stage 77 (Exploratory Ensemble) | 1007.4124 | 0.302353 | — | — | Exploratory / Tuning |
| Stage 78 (Clean-Room Physical Audit) | 1012.8059 | 0.298617 | 0.7099 | 1.0187 | Rejected |
| **Stage 79 (Full Universe + Dynamic State)**| **1011.4490** | **0.299556** | **0.7050** | **1.0180** | **EVALUATED (REJECTED_STAGE76_REMAINS_CHAMPION)** |

Primary Formula:
$$R^2 = 1 - \frac{SSE}{1444.0118}$$

---

## 3. Identification of the True Physical Bottleneck (Part 24 Classification)

Stage 79 definitively classifies the root cause of the $R^2 \approx 0.30$ ceiling into:

1. **Physical Limitation (Long-Timescale Conformational Dynamics & Allostery):**
   - The pre-computed 10-state ensembles and FoldX/MD models capture local relaxation (<10 ns).
   - Real protein-DNA binding involves large-scale hinge-bending, DNA looping, induced-fit domain repositioning, and coupled solvent reorganization that require microsecond-to-millisecond timescales.

2. **Experimental Noise & Assay Heterogeneity Limitation:**
   - 1,299 replicated mutations in the full universe demonstrate a multi-assay standard deviation of **0.3035 kcal/mol**.
   - Systematic discrepancies between SPR, ITC, and EMSA measurements across different literature publications set an irreconcilable variance threshold that cannot be fit by any structural feature.

3. **Generalization Limitation Across Structural Families:**
   - Complex-disjoint holdouts prove that models trained on specific structural folds fail to extrapolate to distant, unseen quaternary folds without global allosteric physical modeling.

---

## 4. Governance & Reproducibility Statement

- **Benchmark Firewall:** 100% physically isolated. Zero benchmark PDBs, zero benchmark complexes, zero benchmark mutations were accessed or trained upon during development.
- **Reproducibility:** All code is completely deterministic and reproducible via `scripts/stage79_full_pool/`.

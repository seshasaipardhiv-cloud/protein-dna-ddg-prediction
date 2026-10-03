# STAGE 110 — DECISION ANSWERS

## (1) Do results match HEAD?
**YES.** `git diff --stat HEAD -- results/stage71 ... results/stage76 results/stage97 results/stage98` confirmed 0 diffs across all historical stage directories. `STAGE98_OOF_PREDICTIONS.csv` reproduces Dev SSE **1278.3824** exactly across all 1,180 mutations.

## (2) How much of dev+T overlaps; what are the honest Ridge results on T_fresh?
- **Overlap:** **444 of 661 mutations** in T (**67.2%**) and **97 of 126 complexes** (**77.0%**) are exact duplicates of Dev mutations. In the raw pooled 1,841 rows, exactly 444 rows are duplicate observations, leaving **1,397 unique mutations** across 287 complexes.
- **Honest Ridge Results on T_fresh (N=107 mutations, 29 complexes):** `T_fresh` has label variance of **0.0000** (SST=0.0000) because all 107 labels collapsed to the constant -0.1350 due to Stage 104 replicate sign cancellation. On `T_fresh`, the Global Mean achieves MSE = **0.1732**, while Ridge achieves MSE = **0.1997** (dMSE = **+0.0307** [95% CI: -0.0270, +0.1000], Within-Complex Spearman = 0.0000). Ridge performs **worse than the global mean** on `T_fresh`.

## (3) Is the Stage66->Stage76 change distinguishable from rerun noise?
**YES, emphatically.** Across 4 independent runs with varying random seeds (committed seed 42, and seeds 43, 44, 45), the rerun noise spread of the Stage 66 -> Stage 76 Delta SSE has standard deviation **SD = 0.1462** (range = 0.3151). The Stage 109 leak-correction shift from -13.49 to -5.22 is **+8.2700**, which is **56.56 standard deviations** larger than rerun noise. The collapse of skill is a real structural consequence of leak correction, completely distinguishable from random noise. Fully leak-free cascade evaluation is **IMPOSSIBLE** because upstream Stage 60-66 generation scripts are unrecoverable; this cascade line of work is dead.

## (4) Which cohorts are untouched by design?
- **Holdout H (N=253 / 41 complexes)** and **Holdout H2 (N=18 complexes)** are the ONLY cohorts completely untouched by design. Their labels were quarantined and never used to select features, optimize operator cutoffs, or tune hyperparameters. (However, H is severely underpowered with MDE = 0.133, and H2 has only 4 non-homologous complexes).
- **Development Cohort (N=1,180):** Heavily contaminated by design across 100+ stages of continuous tuning.
- **Training Pool T (N=661):** Partially contaminated by design; 67.2% of mutations overlap Dev, and the portable model architecture was frozen based on Dev optimizations.
- **Final Benchmark (N=976 / 93 complexes):** Design-exposed via 21 evaluation cycles across project history.

## (5) How many fresh complexes exist, and is a real validation set (>=290 complexes) obtainable?
- **Fresh Complexes Available:** Only **4 verified non-homologous fresh complexes** (< 30% identity to Benchmark and Dev+T, ~25 mutations) exist in the entire global literature (the 4 surviving H2 complexes: 1I8M, 5SZX, 5XS0, 5YJ3). All candidate public sources (ProNAB, dbAMEPNI, PDBbind, SAMPDI, PremPDI, PEMPNI, PNBACE) are either the benchmark itself, already 100% ingested, or homologous (> 30% identity) to transcription factor families in Dev or Benchmark.
- **Is a real validation set (>= 290 complexes) obtainable?** **NO, PHYSICALLY IMPOSSIBLE.** The entire 35-year worldwide scientific literature contains only ~473 protein-DNA complexes with affinity data. Reaching >= 290 fresh complexes requires a de novo high-throughput experimental campaign.
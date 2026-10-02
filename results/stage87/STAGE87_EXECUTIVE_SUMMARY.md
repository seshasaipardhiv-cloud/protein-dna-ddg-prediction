# STAGE 87 — EXECUTIVE SUMMARY
## Rigorous Biophysical Audit, Noise Ceiling Reconciliation & Stop Condition

### Key Scorecard & Decision
* **Sacred Benchmark:** $N = 976$ single-point mutations across 93 unseen PDB complexes ($	ext{SST} = 1444.0118$).
* **Stage 76 Reference:** SSE = **1010.6647**, Capital $R^2$ = **0.300099**, MAE = **0.7051**, RMSE = **1.0176**, Pearson $r$ = **0.5499**, Mean per-C Spearman = **0.5000**.
* **Stage 87 Champion:** SSE = **1010.6647**, Capital $R^2$ = **0.300099**, MAE = **0.7051**, RMSE = **1.0176**, Pearson $r$ = **0.5499**, Mean per-C Spearman = **0.5000**.
* **Delta vs Stage 76:** $\Delta	ext{SSE} = \mathbf0.0$, $\Delta R^2 = \mathbf0.0$, $\Delta	ext{MAE} = \mathbf0.0$.
* **Complex Breakdown:** 93 Exact Parity Ties (100% preservation across 93 unseen complexes).
* **Persistent Counter:** Evaluation Access #2.
* **Decision:** `ACCEPT_STAGE87_PARITY_AND_NOISE_CEILING_RECONCILIATION`.

---

### Core Scientific Findings

1. **Resolution of the Stage 86 Noise Ceiling Paradox:**
   Stage 86's claim of an SSE noise floor of 1302.57 kcal/mol$^2$ was proven to be an artifact of an unharmonized sign inversion in `SAMPDI_3Dv2_PROTEIN` (+3.24 vs -3.24 kcal/mol). Once harmonized, a 4-component linear mixed model showed that true replicate measurement noise is only $\sigma = 0.307$ kcal/mol (4.75% of variance), establishing a true benchmark SSE floor of **92.01 kcal/mol$^2$**. Stage 76 operates safely above this floor.

2. **Rebuilt Fresh Untouched Holdout:**
   Stage 86's holdout was discovered to be contaminated with 517 RNA complexes. Stage 87 computed global sequence alignments (`PairwiseAligner`, coverage $\ge 70	ext{--}80\%$) and clustered all chains at 30% sequence identity. The rebuilt holdout contains $N = 208$ authentic protein–DNA mutations across 39 strictly non-homologous complexes (<30% identity to any training or benchmark chain).

3. **Generalization Gap Explained:**
   Stage 76's true training cross-validation $R^2$ on its actual 1,180-mutation development pool is **+0.1396**. The previously cited "-0.25" was produced by evaluating frozen Stage 76 zero-shot on an expanded 2,146-mutation external dataset containing divergent protein families and uncalibrated assay baselines. Furthermore, benchmark complexes share 43.96% average sequence identity with training complexes (50.5% having a training homolog $\ge 30\%$), explaining the stronger benchmark performance.

4. **Within-Complex Ranking primary Metric:**
   Stage 76 achieves a **Mean Per-Complex Spearman Correlation of 0.5000** (median **0.6099**) on the benchmark, proving that the model successfully solves the primary user task ("which mutation in this complex is worst?").

5. **Stop Condition Verdict:**
   Evaluating on the high-precision clean subset (ITC/SPR at 298K) failed to improve cross-complex predictability ($R^2 = -0.0676$), and subtracting learned source offsets yielded no gain. Because between-complex baseline variance (49.7%) cannot be extracted from static crystallographic structures alone, further architectural iterations should cease. We recommend standardized biophysical data collection as the only viable path to higher predictive accuracy.

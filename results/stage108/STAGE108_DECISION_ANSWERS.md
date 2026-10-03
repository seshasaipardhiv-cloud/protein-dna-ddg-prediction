# STAGE 108 — DECISION (ANSWERS ONLY)

### (1) How many pool/H2 complexes are really non-homologous to the benchmark?
- **Pool Complexes:** Out of 434 total pool complexes (2,088 mutations), **157 complexes (878 mutations) are really non-homologous** to the benchmark (< 30% sequence identity to any benchmark chain under MMseqs2 or BLOSUM62). 277 complexes (1,210 mutations) are homologous (>= 30% identity) and purged.
- **H2 Candidates:** Out of the 18 candidate H2 complexes from Stage 107, **only 4 complexes** (`1I8M`, `5SZX`, `5XS0`, `5YJ3`) with 29 mutations are really non-homologous. 14 complexes (77.8%) share direct sequence identity >= 30% with a benchmark chain and were purged. Because 4 complexes is far below the required power threshold of 40 complexes, H2 is too small to serve as an independent holdout and was merged into Training Pool T.

### (2) Did the cascade use consistent folds?
- **NO.** The Stage 66–76 cascade used severely inconsistent folds.
- Stage 70 experts (`STAGE70_EXPERT_PREDICTIONS_OOF`) were trained using a pre-saved `fold` column with 5 unbalanced folds `[170, 223, 257, 246, 284]`.
- Stages 71–76 called `GroupKFold(n_splits=5)` dynamically, partitioning the 1,180 mutations into 5 equal folds of 236 mutations.
- **183 out of 258 complexes (70.9% of complexes, 855 / 1,180 mutations, 72.5%) were mismatched** between the expert training splits and the cascade validation splits.
- For 72.5% of dev mutations, Stage 71's 'out-of-fold' teacher oracle input was produced by an expert model trained directly on the validation complex (in-fold leakage).

### (3) What is the best honest portable relative error and within-complex rho, with CIs, and is it statistically better than the mean?
- **Best Model:** **Ridge (Inner CV)** on the 71 portable features under 5 repeats of 5-fold direct-identity (single-linkage 30%) CV on Dev + T (1,841 mutations).
- **Relative Error:** **0.9609**, 95% bootstrap CI **[0.9220, 0.9911]**.
- **Within-Complex Spearman:** **0.2302**, 95% bootstrap CI **[0.1402, 0.2888]**.
- **Statistically Better than the Mean?** **YES.** The paired complex-level bootstrap difference vs the Global Mean baseline is **ΔRel = -0.0439**, 95% bootstrap CI **[-0.0830, -0.0127]** (strictly excludes zero, P(RelErr < Mean) = 99.4%).
- (In contrast, the Portable Stage 98 Two-Tower achieves Relative Error = 0.9932 [0.9371, 1.0548] with paired ΔRel CI [-0.0675, +0.0509], which is NOT statistically significantly better than the mean).

### (4) What sample size would be needed to detect a 0.05 improvement in relative error?
- To detect a **0.05 improvement in relative error** at 80% power (α = 0.05 two-sided, β = 0.20), the required standard error of relative error is SE <= 0.0126.
- Depending on cohort properties:
  - On **Holdout H** (label variance 0.73, complex-clustered): **~107 complexes (~660 mutations)** would be required. (The existing 41 complexes in H can only detect improvements >= 0.0808).
  - On **Training Pool T** (label variance 0.58): **~47 complexes (~246 mutations)** would be required.
  - On **Dev Cohort** (label variance 1.26): **~18 complexes (~81 mutations)** would be required.
- Therefore, to detect a 0.05 improvement on a fresh zero-homology holdout with properties similar to H, a sample of at least **~100 complexes (600–700 mutations)** is necessary.

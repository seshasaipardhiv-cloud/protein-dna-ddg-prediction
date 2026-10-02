# STAGE 88 EXECUTIVE SUMMARY: BENCHMARK AUDIT & SCIENTIFIC FINDINGS

**Reference Champion (Stage 76)**: SSE = **1010.6647**, Capital $R^2$ = **0.300099**, MAE = **0.7051**, RMSE = **1.0176**  
**Stage 88 Candidate**: SSE = **1088.7430**, Capital $R^2$ = **0.246029**, MAE = **0.7348**, RMSE = **1.0562**  
**Benchmark Progress**: $\Delta\text{SSE} = \mathbf{+78.0783}$, $\Delta R^2 = \mathbf{-0.054070}$, $\Delta\text{MAE} = \mathbf{+0.0297}$, $\Delta\text{RMSE} = \mathbf{+0.0386}$  
**Complex Record**: **28 Wins / 65 Losses / 0 Ties** across 93 unseen complexes (Net **-37** wins, permutation $p = 1.0000$)  
**Paired Bootstrap 95% CI**: **[+38.1814, +129.5915]**  
**Verdict**: **REJECTED (STAGE 76 RETAINED AS OFFICIAL CHAMPION)**

### Key Scientific Findings:
1. **Resolved Step 0 Audits**: Proved Stage 76 training labels match PNBACE/PEMPNI ($r > 0.99$); demonstrated that DNA sources were ingested positive destabilizing ($+0.804$ kcal/mol) and flipped them to project standard; proved Pearson $-0.34$ was a mathematical artifact of zero-feature collapse under GroupKFold fold-mean shrinkage.
2. **Harmonized Pool $P^*$ & Strict Splits (Step 1)**: Corrected labels across 2,146 mutations (458 complexes) and generated honest $V_{30}$ (197 clusters) and $V_{70}$ (260 clusters) sequence identity splits.
3. **Retrained Architecture (Step 2)**: Retraining on corrected labels reduced $V_{30}$ SSE by **-576.75** vs original labels, generating monotonic scaling across 25% -> 50% -> 75% -> 100% pool size.
4. **Homology-Template Channel (Step 3)**: Aligned query mutations to training-fold homologs and mapped mutated positions, delivering $V_{70}\ \Delta\text{SSE} = \mathbf{-164.69}$ with zero degradation on $V_{30}$. On benchmark, strictly deferred (0 active), preserving safety.
5. **Invariant Evolutionary Channel (Step 4)**: Extracted ESM-2 masked-marginal log-odds and PSSM conservation scores with within-complex robust-z normalization, delivering $V_{70}\ \Delta\text{SSE} = \mathbf{-406.19}$ and $V_{30}\ \Delta\text{SSE} = \mathbf{-138.69}$ on development CV.
6. **Cross-Fold Shift Failure (Step 7 Benchmark)**: On the benchmark, where 96.5% of mutations have <30% identity to training folds, the conservation head predicted an unexpected positive shift (+0.1857 kcal/mol bias), inflating SSE by +78.08 on unseen complexes.
7. **Governance Enforcement**: Because Benchmark $\Delta\text{SSE} > 0$, the candidate is **REJECTED**, and Stage 76 is definitively retained as the champion.

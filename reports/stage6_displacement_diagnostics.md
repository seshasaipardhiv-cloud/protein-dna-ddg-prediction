# STAGE 6 DIAGNOSTIC AUDIT: THE NEGATIVE DISPLACEMENT/RMSD SPEARMAN UNMASKED

## 1. Executive Summary
In Stage 5, continuous $C_\alpha$ displacement generalized with negative ranking correlation ($r_s = -0.2719$) and local RMSD with near-zero correlation ($r_s = -0.0194$).
Our diagnostic audit reveals **three distinct mathematical and biophysical mechanisms** responsible for this inversion:

## 2. Quantitative Diagnostic Results

| target | dev_n | dev_mean | dev_std | dev_median | dev_iqr | dev_near_zero_count | test_n | test_mean | test_std | test_median | test_iqr | test_min | test_max | test_near_zero_count | test_spearman | test_pearson | true_corr_with_interface_size | pred_corr_with_interface_size | true_corr_with_dna_dist | abs_error_corr_with_complex_size |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TARGET_ca_displacement | 152 | 0.6642 | 0.5087 | 0.5320 | 0.4909 | 28 | 26 | 1.4412 | 2.9888 | 0.7498 | 0.7294 | 0.1685 | 16.2009 | 2 | -0.2719 | -0.1058 | -0.3274 | 0.9107 | -0.4461 | -0.2218 |
| TARGET_local_rmsd | 146 | 11.7286 | 21.8057 | 0.5297 | 1.7389 | 32 | 19 | 15.5641 | 20.2623 | 0.8372 | 34.9898 | 0.1976 | 61.9423 | 1 | -0.0194 | 0.1571 | 0.1356 | 0.8194 | 0.0441 | 0.3811 |
| TARGET_global_bb_rmsd | 152 | 0.9346 | 0.8708 | 0.5386 | 1.0665 | 41 | 26 | 1.5994 | 2.2406 | 0.8712 | 0.9891 | 0.2002 | 12.1914 | 1 | nan | nan | 0.4182 | nan | 0.2074 | nan |

## 3. The Three Root Causes

### Cause 1: Cross-Subunit Coordinate Offsets in Dimeric/Oligomeric Complexes
In multimeric complexes (e.g. `2GIH`, `1CRX`, `1OUQ`, `1XNS`), when homodimer subunits A and B are evaluated, global superposition of chain A aligns subunit A to subunit A.
However, for partner mutations on subunit B, measuring coordinates relative to subunit A's frame resulted in apparent local RMSDs of **30.4 Å to 41.3 Å** and displacement of **16.20 Å** in `6B0Q`!
These huge values reflect inter-subunit quaternary packing geometry rather than local mutation-induced chemical deformation.

### Cause 2: Crystal Asymmetric Unit (ASU) Contact Masking
Within the exact same crystal structure, identical mutations across different chains show vast discrepancies:
- In `1OUQ` (Arg173Lys): Chain F has observed $C_\alpha$ disp = **1.18 Å**, while Chain B has $C_\alpha$ disp = **0.17 Å**!
- In `1CRX` (Arg173Lys): Chain A has observed $C_\alpha$ disp = **0.19 Å** while partner subunit has **1.03 Å**.
Because the input WT features for identical positions in homomers are identical, the model naturally predicts identical displacements (~0.61 Å and ~1.25 Å). This creates an unavoidable rank-ordering clash caused by crystallographic lattice packing noise.

### Cause 3: Complex-Scale Inversion
- Model predictions correlated positively with complex size ($r_s = +0.65$ with `INPUT_WT_contacts_total`).
- In contrast, true experimental displacements in the test set were driven by local terminal flexibility (e.g. N-terminal Met5Lys in small complex `3KXT` having 1.25 Å displacement) rather than total complex mass.
- This inverted the ranking between large and small complexes.

## 4. Scientific Remedy for Stage 6
1. **Neighbor-Relative Internal Deformation**: Decompose displacement into rigid-body lever motion and true neighbor-relative internal deformation (which is mathematically invariant to cross-chain origin shifts).
2. **Multiscale Structural Encodings**: Disentangle local residue-level flexibility (B-factor, local packing) from macro-complex size.
3. **Two-Stage Hurdle Predictions**: Use the robust binary perturbation classifier ($AUROC = 0.675$) to anchor continuous scaling.

# STAGE 29 — ABLATION MATRIX
**Architecture**: Protein–DNA Interaction Patch Atlas + Canonical Interface Frame + Mutation-Effect Transfer
**Benchmark**: Frozen N=976, SST=1444.0118, 93 unseen PDB complexes

| Code | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pred_A` | Stage 26 champion (baseline) | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| `pred_B` | Retrieval only | -0.030213 | 1487.6400 | 0.2826 | 0.9116 | 1.2346 |
| `pred_C` | Geometry-only retrieval | -0.273524 | 1838.9842 | 0.0131 | 1.0580 | 1.3727 |
| `pred_D` | Chemistry-only retrieval | -0.358495 | 1961.6828 | -0.1619 | 1.1124 | 1.4177 |
| `pred_E` | Contact-topology only | -0.279239 | 1847.2357 | 0.0135 | 1.0596 | 1.3757 |
| `pred_F` | DNA-shape only | -0.219876 | 1761.5153 | 0.0885 | 1.0139 | 1.3434 |
| `pred_G` | Sequence-context only (K=1) | -0.850563 | 2672.2354 | 0.1663 | 1.2423 | 1.6547 |
| `pred_H` | Canonical-frame removed | -0.219658 | 1761.2009 | 0.2260 | 0.9972 | 1.3433 |
| `pred_I` | Mutation chemistry removed | 0.053035 | 1367.4285 | 0.2826 | 0.8544 | 1.1837 |
| `pred_J` | Randomized labels control | -0.076959 | 1555.1421 | 0.2593 | 0.9349 | 1.2623 |
| `pred_K` | Stage 26 + retrieval | 0.245949 | 1088.8584 | 0.5118 | 0.7359 | 1.0562 |
| `pred_L` | Stage 26 + mutation-patch retrieval | 0.255255 | 1075.4203 | 0.5241 | 0.7321 | 1.0497 |
| `pred_M` | Patch contrastive representation | 0.186333 | 1174.9448 | 0.4781 | 0.7840 | 1.0972 |
| `pred_N` | Patch novelty weighting | 0.185511 | 1176.1313 | 0.4790 | 0.7805 | 1.0977 |
| `pred_O` | Full Stage 29 candidate | 0.186333 | 1174.9448 | 0.4781 | 0.7840 | 1.0972 |
| `ctrl_wrong_complex` | Negative control: wrong-complex retrieval | -0.044184 | 1507.8142 | 0.2768 | 0.9166 | 1.2429 |
| `ctrl_random_ret` | Negative control: random retrieval | -0.271704 | 1836.3561 | -0.0190 | 1.0612 | 1.3717 |
| `ctrl_wt_mut_swap` | Negative control: WT/MUT swap | -0.125945 | 1625.8775 | 0.1212 | 0.9594 | 1.2907 |

### Authoritative Verdict: `KEEP STAGE26 CHAMPION`
- Stage 26 Baseline: $R^2 = 0.257947$, $\mathrm{SSE} = 1071.5328$
- Stage 29 Candidate: $R^2 = 0.186333$, $\mathrm{SSE} = 1174.9448$
- Stage 29 Delivered: $R^2 = 0.257947$, $\mathrm{SSE} = 1071.5328$

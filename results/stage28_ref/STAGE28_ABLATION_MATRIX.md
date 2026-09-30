# STAGE 28 REF — ABLATION MATRIX
**Architecture**: Recognition Energy Field (base + shape + context bilinear)

Evaluated on Frozen Benchmark ($N=976$, $\mathrm{SST}=1444.0118$, 93 unseen complexes).

| ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `pred_01` | Stage 26 champion (baseline) | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| `pred_02` | Recognition matrix only (no bias) | 0.118388 | 1273.0586 | 0.4372 | 0.8317 | 1.1421 |
| `pred_03` | No protein branch | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| `pred_04` | No DNA branch | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| `pred_05` | No base readout | 0.098096 | 1302.3598 | 0.4179 | 0.8510 | 1.1552 |
| `pred_06` | No shape readout | 0.114657 | 1278.4452 | 0.4373 | 0.8336 | 1.1445 |
| `pred_07` | No context field | -1.722326 | 3931.0712 | -0.4216 | 1.5064 | 2.0069 |
| `pred_08` | No profile retrieval (N/A) | 0.112701 | 1281.2699 | 0.4372 | 0.8387 | 1.1458 |
| `pred_09` | No external pretraining (N/A) | 0.112701 | 1281.2699 | 0.4372 | 0.8387 | 1.1458 |
| `pred_10` | No field difference (MUT field only) | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| `pred_11` | No uncertainty (fixed variance) | 0.112701 | 1281.2699 | 0.4372 | 0.8387 | 1.1458 |
| `pred_12` | No epistasis (N/A) | 0.112701 | 1281.2699 | 0.4372 | 0.8387 | 1.1458 |
| `pred_13` | Random protein-DNA pairing | -0.122341 | 1620.6742 | 0.0426 | 0.9568 | 1.2886 |
| `pred_14` | Shuffled DNA positions | -0.063929 | 1536.3257 | 0.0393 | 0.9387 | 1.2546 |
| `pred_15` | Shuffled protein positions | -0.058882 | 1529.0379 | 0.0506 | 0.9345 | 1.2517 |
| `pred_16` | Random recognition profiles | -0.164627 | 1681.7358 | -0.0056 | 0.9780 | 1.3127 |
| `pred_17` | WT/MUT labels swapped | -0.539829 | 2223.5315 | -0.4372 | 1.0771 | 1.5094 |
| `pred_18` | Random shape features | -0.087616 | 1570.5302 | -0.0141 | 0.9484 | 1.2685 |
| `pred_19` | Random recognition matrix | -0.150960 | 1662.0004 | 0.0041 | 0.9692 | 1.3049 |
| `pred_20` | Full Stage 28 (final candidate) | 0.112701 | 1281.2699 | 0.4372 | 0.8387 | 1.1458 |

### Verdict
- **Stage 26 Champion (Baseline)**: $R^2 = 0.257947$, $\mathrm{SSE} = 1071.5328$
- **Stage 28 Candidate**: $R^2 = 0.112701$, $\mathrm{SSE} = 1281.2699$
- **Safety Gate Verdict**: `KEEP STAGE26 CHAMPION`

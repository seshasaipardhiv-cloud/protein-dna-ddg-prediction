# STAGE 27 — ABLATION MATRIX

Evaluated on Frozen Benchmark ($N=976$, $\mathrm{SST}=1444.0118$, 93 unseen complexes).

| Model ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | Stage 25 champion | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **B** | Stage 25 + simple complex set statistics | 0.257886 | 1071.6217 | 0.5248 | 0.7306 | 1.0478 |
| **C** | Stage 25 + DeepSets context | 0.257949 | 1071.5307 | 0.5248 | 0.7308 | 1.0478 |
| **D** | Stage 25 + latent regime router | 0.258048 | 1071.3868 | 0.5249 | 0.7303 | 1.0477 |
| **E** | D + mixture experts | 0.258001 | 1071.4555 | 0.5246 | 0.7308 | 1.0478 |
| **F** | E + residual orthogonalization | 0.257975 | 1071.4927 | 0.5247 | 0.7308 | 1.0478 |
| **G** | F + DRO | 0.257959 | 1071.5165 | 0.5248 | 0.7308 | 1.0478 |
| **H** | G + OT regime transport | 0.258068 | 1071.3591 | 0.5249 | 0.7307 | 1.0477 |
| **I** | H + OOD shrinkage | 0.257953 | 1071.5248 | 0.5248 | 0.7308 | 1.0478 |
| **J** | Full Stage 27 candidate | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **K** | Full without set context (single-mutation mode) | 0.257947 | 1071.5331 | 0.5248 | 0.7308 | 1.0478 |
| **L** | Full without regime routing (uniform mixture) | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **M** | Full without expert diversity loss | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **N** | Full without OT transport | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **O** | Full without OOD gate | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **P** | Random regime assignments | 0.257948 | 1071.5326 | 0.5248 | 0.7308 | 1.0478 |
| **Q** | Shuffled complex identities | 0.257630 | 1071.9910 | 0.5240 | 0.7329 | 1.0480 |
| **R** | Shuffled complex feature sets | 0.256958 | 1072.9617 | 0.5233 | 0.7340 | 1.0485 |
| **S** | Benchmark-label-independent random context | 0.261273 | 1066.7299 | 0.5284 | 0.7290 | 1.0454 |

### Key Findings & Verdict
- **Baseline Stage 26 Delivery**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$.
- **Full Stage 27 Candidate**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5329$.
- **Final Safety Gate Verdict**: `KEEP STAGE26 CHAMPION`.

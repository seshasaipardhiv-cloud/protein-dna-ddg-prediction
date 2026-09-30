# STAGE 26 — ABLATION MATRIX

Evaluated on Frozen Benchmark ($N=976$, $\mathrm{SST}=1444.0118$, 93 unseen complexes).

| Model ID | Description | $R^2$ | SSE | Pearson $r$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A** | Stage 25 Working Champion | 0.257947 | 1071.5329 | 0.5248 | 0.7308 | 1.0478 |
| **B** | Local WT->MUT graph difference | 0.271119 | 1052.5127 | 0.5275 | 0.7258 | 1.0385 |
| **C** | Mechanism decomposition | 0.257123 | 1072.7233 | 0.5248 | 0.7320 | 1.0484 |
| **D** | C + complex GRL | 0.258119 | 1071.2853 | 0.5240 | 0.7307 | 1.0477 |
| **E** | D + cross-complex contrastive | 0.258318 | 1070.9982 | 0.5244 | 0.7306 | 1.0475 |
| **F** | E + DRO | 0.258252 | 1071.0927 | 0.5245 | 0.7306 | 1.0476 |
| **G** | F + mechanism-aware pairwise loss | 0.258182 | 1071.1934 | 0.5246 | 0.7307 | 1.0476 |
| **H** | G + counterfactual deletion | 0.258108 | 1071.3003 | 0.5247 | 0.7307 | 1.0477 |
| **I** | H + counterfactual restoration | 0.258030 | 1071.4135 | 0.5248 | 0.7307 | 1.0477 |
| **J** | I + mechanism prototypes | 0.257999 | 1071.4584 | 0.5247 | 0.7306 | 1.0478 |
| **K** | J + global beta correction | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| **L** | Full Stage 26 candidate | 0.257947 | 1071.5328 | 0.5248 | 0.7308 | 1.0478 |
| **M** | Full model without adversarial invariance | 0.258288 | 1071.0404 | 0.5236 | 0.7307 | 1.0476 |
| **N** | Full model without contrastive learning | 0.258119 | 1071.2853 | 0.5240 | 0.7307 | 1.0477 |
| **O** | Full model without DRO | 0.258288 | 1071.0404 | 0.5236 | 0.7307 | 1.0476 |
| **P** | Full model without counterfactual features | 0.255508 | 1075.0548 | 0.5232 | 0.7274 | 1.0495 |
| **Q** | Random mechanism control | 0.255833 | 1074.5855 | 0.5215 | 0.7302 | 1.0493 |
| **R** | Shuffled WT/MUT control | 0.255649 | 1074.8514 | 0.5217 | 0.7315 | 1.0494 |
| **S** | Shuffled mechanism labels | 0.251823 | 1080.3762 | 0.5169 | 0.7354 | 1.0521 |
| **T** | Shuffled residuals control | 0.257225 | 1072.5758 | 0.5228 | 0.7323 | 1.0483 |

### Key Findings & Verdict
- **Working Champion Baseline (Model A)**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5330$.
- **Full Stage 26 Candidate (Model L)**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$.
- **Final Safety Gate Verdict**: `PROMOTE STAGE26`.

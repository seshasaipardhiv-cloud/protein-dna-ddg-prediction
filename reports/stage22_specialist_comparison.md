# Stage 22: Structural Specialists Specification & Comparative Audit

## 1. Executive Summary & Governance Lock

In accordance with **Stage 22 Section 2**, the three structural prediction models developed across Stages 18–21 are formally frozen:
1. **Specialist V0 (Structure-ViT Small-A, P2 radial embedding):** Canonical benchmark holder for unseen-family generalization ($R^2 = +0.2883$, Pearson $r = +0.5825$).
2. **Specialist G4 (Geometry-Aware ViT Small-A, G4 relative structural bias):** In-family and local geometry specialist ($R^2 = +0.5112$, Pearson $r = +0.7211$ on WT-complex CV; lower cross-seed family MAE $0.7898$ Å).
3. **Specialist H5 (HistGradientBoosting Interface Baseline):** Classical feature-engineered specialist with high sensitivity to global volume changes and broad contact capacity.

All three specialists are permanently frozen in [`results/stage22/STAGE22_SPECIALIST_SPECS.json`](file:///a:/project/results/stage22/STAGE22_SPECIALIST_SPECS.json). No specialist architecture, loss function, or hyperparameter may be altered during router optimization.

## 2. Comparative Specialist Specifications

| Property | Specialist V0 | Specialist G4 | Specialist H5 |
| :--- | :--- | :--- | :--- |
| **Origin Stage** | Stage 20 | Stage 21 | Stage 18 / 19 |
| **Model Family** | Structure-ViT Small-A | Geometry-Aware ViT Small-A | HistGradientBoosting |
| **Input Representation** | 16-dim WT-only tokens | 16-dim tokens + pairwise 3D geometry | 76 tabular interface features |
| **Geometric Encoding** | P2 continuous radial embedding | Gaussian RBF + binned pairwise distance/seq/role bias | Multiscale radial shells + groove metrics |
| **Parameter Count** | 594,561 | 594,656 (+92 params) | ~1,500 tree splits |
| **Family-Grouped $R^2$** | **+0.2883** | +0.2027 | +0.0994 |
| **Family Pearson $r$** | **+0.5825** | +0.4908 | +0.3903 |
| **Family Spearman $ho$** | +0.6172 | **+0.6558** | +0.4039 |
| **WT-Complex $R^2$** | +0.4222 | **+0.5112** | +0.2812 |
| **WT-Complex Pearson $r$** | +0.6651 | **+0.7211** | +0.5312 |
| **5-Seed Family MAE** | 0.8035 Å | **0.7898 Å** | Deterministic (0.9572 Å) |
| **5-Seed $R^2$ Std Dev** | 0.0671 | **0.0226** | N/A |
| **Specialist Strength** | Unseen family linear transfer | Familiar complex & local contact packing | Global volume & distal perturbation |

## 3. Strict Out-of-Fold (OOF) Stacking Governance

Per Section 3 and Section 6:
- **Exposed D4 Benchmark ($N=20$):** Strictly unpeeked and untouched. Zero router weights, gating thresholds, or regime definitions will be tuned using D4.
- **Leakage Prevention:** Routers will never be trained on in-sample specialist predictions. In all cross-validation experiments, specialist predictions are generated exclusively out-of-fold prior to router fitting.

## 4. Benchmark Hashes Immutability Check

- Stage 10: `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f` (VERIFIED)
- D2: `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8` (VERIFIED)
- D3: `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28` (VERIFIED)
- D4: `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c` (VERIFIED)
- D5: `9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea` (VERIFIED - DO_NOT_MANUFACTURE status locked)
- Historical Stage 76 Champion: $R^2 = 0.300099$, $\text{RMSE} = 1.0176$, $\text{MAE} = 0.7051$, Pearson $r = 0.5499$ (VERIFIED)

# Stage 23: Frozen Model Registry and Pre-Validation Architecture Lock

## 1. Governance & Immutability Lock

Per **Section 2** of the Stage 23 Specification:
- All four candidate structural models (V0, G4, H5, R3) are permanently frozen.
- No further hyperparameter tuning, model scaling, or architecture modifications are permitted.
- Historical benchmark hashes are verified and locked:
  * Stage 10: `51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f` (Verified)
  * D2: `758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8` (Verified)
  * D3: `8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28` (Verified)
  * D4: `4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c` (Verified, Retrospective Reference Only)
  * D5: `9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea` (Verified, `DO_NOT_MANUFACTURE` Pre-Registered Status)

## 2. Frozen Model Portfolio Specifications

| Model Identifier | Architecture | Parameter Count / Features | Inductive Bias / Routing Logic | Canonical Role |
|---|---|---:|---|---|
| **Model V0** | Structure-ViT Small-A (P2) | 594,561 params | Radial distance from mutation site | **Canonical Generalization Champion** (Family $R^2 = +0.2883$) |
| **Model G4** | Geometry-ViT Small-A | 594,656 params | 5 Distance Bins, Sequence Separation, Relative Roles | **Geometry Specialist** (WT-Complex $R^2 = +0.5053$) |
| **Model H5** | HistGradientBoosting | 76 tabular features | Multiscale contact density & local fields | Legacy Structural Specialist |
| **Model R3** | Learned Regime Router | 27 WT regime features | Softmax weighting: $w_{V0}y_{V0} + w_{G4}y_{G4} + w_{H5}y_{H5}$ | **Familiar-Complex Champion** (WT-Complex $R^2 = +0.5491$) |

## 3. Downstream Validation Objectives (Stage 23)

1. Independent validation of structural deformation predictions on untouched data.
2. Forensic verification of the $\Delta\Delta G$ learning curve ($N=50 	o 175$).
3. Testing the hypothesis that structural features provide incremental value over chemistry under strict nested outer holdout cross-validation.

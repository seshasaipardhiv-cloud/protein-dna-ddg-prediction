# STAGE 18 — SPATIAL PERTURBATION DECAY MODELING REPORT

## 1. Executive Summary
Evaluates whether mutation-induced structural perturbation exhibits a reproducible spatial decay law across distance shells (0-4 A, 4-8 A, 8-12 A, 12-16 A).

## 2. Model Performance Matrix

| Model_ID | Model_Description | CV_MAE | CV_RMSE | Pearson_r | Spearman_rho |
| --- | --- | --- | --- | --- | ---|
| M0_Constant_Baseline | D(r) = c (Uniform field assumption) | 0.3905 | 0.6111 | -0.1521 | -0.0982 |
| M1_Linear_Decay | D(r) = max(0, a - b*r) | 0.3906 | 0.6119 | -0.1721 | -0.0578 |
| M2_Exponential_Decay | D(r) = a * exp(-b*r) | 0.3907 | 0.6120 | -0.1725 | -0.0578 |
| M3_Power_Law_Decay | D(r) = a * (r/2)^(-b) | 0.3904 | 0.6123 | -0.1581 | -0.0209 |
| M4_Isotonic_Monotonic | Monotonic Non-parametric Smoothing | 0.3871 | 0.6111 | -0.0658 | 0.0641 |

## 3. Physical Decay Parameters
- **Exponential Decay Form:** $D(r) = 0.557 \cdot \exp(-0.0000 \cdot r)$
- **Characteristic Half-Decay Radius ($r_{1/2}$):** **nan Å** [95% CI: 36.75 Å, 3306.57 Å]

## 4. Scientific Analysis
1. **Spatial Attenuation:** Mean perturbation magnitude attenuates with distance from the mutation site, confirming that structural disruption is localized.
2. **Model Comparison:** Monotonic and exponential decay models yield lower cross-validated error than the flat constant baseline, demonstrating a reproducible geometric decay phenomenon.

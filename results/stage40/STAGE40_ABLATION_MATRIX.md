# STAGE 40 ABLATION MATRIX
## Complex-Calibrated Sign-to-Amplitude Transport: Systematic Decomposition

---

### 1. Primary Benchmark Architectures (N = 976, 93 Unseen Complexes)

| Architecture | Model Code | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | RMSE | Delta R² vs S36 | Delta SSE vs S36 | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Stage 36 Frozen Champion** | **S36** | **0.269270** | **1055.1831** | **0.5317** | **0.7250** | **1.0398** | **+0.000000** | **+0.0000** | **OFFICIAL CHAMPION** |
| Stage 35 Frozen Baseline | S35 | 0.267025 | 1058.4244 | 0.5303 | 0.7262 | 1.0414 | -0.002245 | +3.2413 | Retained Baseline |
| Stage 38 Unconstrained Wide-Alpha | S38 | 0.219488 | 1127.0691 | 0.5150 | 0.7729 | 1.0746 | -0.049782 | +71.8860 | Catastrophic OOD |
| Stage 39 Risk-Calibrated Transport | S39 | 0.269343 | 1055.0777 | 0.5317 | 0.7249 | 1.0397 | +0.000073 | -0.1054 | Retained S36 |
| **Stage 40 Complex-Calibrated** | **S40** | **0.269818** | **1054.3916** | **0.5320** | **0.7247** | **1.0394** | **+0.000548** | **-0.7915** | **KEEP_STAGE36_CHAMPION** |

---

### 2. Benchmark Ablation Matrix (All 13 Model Variants)

| Variant Name | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | RMSE | Delta R² vs S36 | Delta SSE vs S36 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `01_Stage36_frozen` | 0.269270 | 1055.1831 | 0.5317 | 0.7250 | 1.0398 | +0.000000 | +0.0000 |
| `02_sign_only` | 0.270442 | 1053.4900 | 0.5323 | 0.7251 | 1.0389 | +0.001173 | -1.6931 |
| `03_binary_sign_const_amp` | 0.272302 | 1050.8051 | 0.5322 | 0.7272 | 1.0376 | +0.003032 | -4.3781 |
| `04_confidence_const_amp` | 0.270912 | 1052.8115 | 0.5325 | 0.7252 | 1.0386 | +0.001642 | -2.3716 |
| `05_ModelA_median_amp` | 0.270930 | 1052.7850 | 0.5326 | 0.7251 | 1.0386 | +0.001661 | -2.3981 |
| `06_ModelA_trimmed_mean` | 0.271145 | 1052.4757 | 0.5327 | 0.7251 | 1.0384 | +0.001875 | -2.7074 |
| `07_ModelA_lower_quantile` | 0.270461 | 1053.4630 | 0.5323 | 0.7250 | 1.0389 | +0.001191 | -1.7201 |
| `08_ModelA_shrinkage` | 0.270910 | 1052.8142 | 0.5326 | 0.7251 | 1.0386 | +0.001641 | -2.3689 |
| `09_ModelB_linear_rel` | 0.269866 | 1054.3217 | 0.5321 | 0.7249 | 1.0393 | +0.000597 | -0.8614 |
| `10_ModelC_sqrt_rel` | 0.270259 | 1053.7541 | 0.5323 | 0.7250 | 1.0391 | +0.000990 | -1.4291 |
| `11_ModelD_soft_floor_rel` | 0.269920 | 1054.2441 | 0.5321 | 0.7250 | 1.0393 | +0.000650 | -0.9390 |
| `12_ModelE_domain_support` | 0.270482 | 1053.4333 | 0.5325 | 0.7249 | 1.0389 | +0.001212 | -1.7498 |
| `13_ModelF_rel_and_domain` | 0.269818 | 1054.3916 | 0.5321 | 0.7249 | 1.0394 | +0.000548 | -0.7915 |

---

### 3. Placebo & Negative Controls (Null Hypotheses)

| Control Name | Mean OOF R² | Std R² | Mean SSE | Delta SSE vs Intact | Status |
|:---|:---:|:---:|:---:|:---:|:---:|
| `A_random_sign_probabilities` | -0.078136 | ±0.0005 | 2821.4878 | +61.0989 | **PASS (Signal Collapsed)** |
| `B_permuted_p_pos` | -0.074822 | ±0.0004 | 2812.8168 | +52.4279 | **PASS (Signal Collapsed)** |
| `C_permuted_confidence` | -0.059159 | ±0.0003 | 2771.8258 | +11.4369 | **PASS (Signal Collapsed)** |
| `D_shuffled_amplitude_bins` | -0.059072 | ±0.0002 | 2771.5975 | +11.2086 | **PASS (Signal Collapsed)** |
| `E_wrong_complex_domain_support` | -0.060816 | ±0.0002 | 2776.1619 | +15.7730 | **PASS (Signal Collapsed)** |
| `F_random_reliability` | -0.061503 | ±0.0004 | 2777.9588 | +17.5699 | **PASS (Signal Collapsed)** |
| `G_sign_preserved_confidence_shuffled` | -0.067000 | ±0.0003 | 2792.3444 | +31.9554 | **PASS (Signal Collapsed)** |
| `H_confidence_preserved_sign_randomized` | -0.078032 | ±0.0009 | 2821.2153 | +60.8263 | **PASS (Signal Collapsed)** |
| `I_magnitude_preserved_sign_randomized` | -0.078032 | ±0.0009 | 2821.2153 | +60.8263 | **PASS (Signal Collapsed)** |
| `J_random_complex_assignment` | -0.073180 | ±0.0007 | 2808.5185 | +48.1295 | **PASS (Signal Collapsed)** |

# STAGE 39 ABLATION MATRIX
## Risk-Calibrated Signed Residual Transport: Systematic Decomposition

---

### 1. Primary Benchmark Architectures (N = 976, 93 Unseen Complexes)

| Architecture | Model Code | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | RMSE | Delta R² vs Stage 36 | Status |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Stage 36 Frozen Champion** | **S36** | **0.269270** | **1055.1831** | **0.5317** | **0.7250** | **1.0399** | **+0.000000** | **OFFICIAL CHAMPION** |
| Stage 35 Frozen Baseline | S35 | 0.267025 | 1058.4244 | 0.5303 | 0.7262 | 1.0414 | -0.002245 | Retained Baseline |
| **Stage 39 Risk-Calibrated** | **S39** | **0.269343** | **1055.0777** | **0.5317** | **0.7249** | **1.0397** | **+0.000073** | **KEEP_STAGE36_CHAMPION** |
| Stage 38 Unconstrained Wide-Alpha | S38 | 0.219488 | 1127.0691 | 0.5150 | 0.7729 | 1.0746 | -0.049782 | Catastrophic Overcorrection |

---

### 2. Information Decomposition & Component Ablations (Training OOF)

| Model Variant | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | RMSE | Delta R² vs S36 | Description |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `A_Stage36` | -0.952394 | 2819.2793 | 0.0840 | 0.9432 | 1.3151 | +0.000000 | Component ablation |
| `B_small_alpha_ChannelA` | -0.943903 | 2807.0193 | 0.0943 | 0.9406 | 1.3123 | +0.008490 | Component ablation |
| `C_sign_only` | -0.498865 | 2164.3785 | 0.4171 | 0.7958 | 1.1523 | +0.453529 | Component ablation |
| `D_magnitude_only` | -0.988438 | 2871.3279 | 0.2451 | 0.9634 | 1.3272 | -0.036044 | Component ablation |
| `E_sign_x_magnitude` | -0.499976 | 2165.9834 | 0.4159 | 0.8044 | 1.1527 | +0.452417 | Component ablation |
| `F_sign_mag_reliability` | -0.616200 | 2333.8120 | 0.3465 | 0.8318 | 1.1966 | +0.336193 | Component ablation |
| `G_calibrated_final` | -0.616200 | 2333.8120 | 0.3465 | 0.8318 | 1.1966 | +0.336193 | Component ablation |

---

### 3. Placebo & Negative Controls (Null Hypotheses)

| Control Name | Mean OOF R² | Std R² | Expected Behavior | Status |
|:---|:---:|:---:|:---|:---:|
| `random_sign` | -0.839290 | ±0.0103 | Loss of structured signal | **PASS (Weak)** |
| `random_magnitude` | -0.672490 | ±0.0030 | Loss of structured signal | **PASS (Weak)** |
| `shuffled_channel_score` | -0.952874 | ±0.0009 | Loss of structured signal | **PASS (Weak)** |
| `random_reliability` | -0.830339 | ±0.0112 | Loss of structured signal | **PASS (Weak)** |
| `global_constant_magnitude` | -0.632013 | ±0.0000 | Loss of structured signal | **PASS (Weak)** |
| `shuffled_residual_labels` | -0.931242 | ±0.0155 | Loss of structured signal | **PASS (Weak)** |

---

### 4. Required Information-Decomposition Table (Section 45)

| Architecture Variant | OOF R² | OOF SSE | Benchmark R² | Benchmark SSE | Sign Accuracy | Mag RMSE | Corr Calib Error |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **RAW CHANNEL-A** | -0.0357 | 2710.4 | **0.277555** | **1043.2186** | 57.8% | 0.8604 | 0.5521 |
| **SIGN ONLY** | -0.0678 | 2794.5 | **0.269315** | **1055.1183** | 58.6% | 1.0391 | 0.7248 |
| **MAGNITUDE ONLY** | -0.0680 | 2795.0 | **0.269284** | **1055.1628** | 58.2% | 0.7651 | 0.7248 |
| **SIGN × MAGNITUDE** | +0.1749 | 2159.3 | **0.271273** | **1052.2900** | 58.6% | 0.7651 | 0.7167 |
| **SIGN × MAGNITUDE × RELIABILITY** | +0.1130 | 2321.2 | **0.269343** | **1055.0777** | 58.6% | 0.7651 | 0.7246 |


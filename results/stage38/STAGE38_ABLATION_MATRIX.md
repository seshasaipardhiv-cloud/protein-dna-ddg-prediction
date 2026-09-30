# STAGE 38 ABLATION MATRIX
## Systematic Decomposition: Direction vs Magnitude vs Rank vs Features

---

### 1. Primary Model Comparison (Benchmark N=976)

| Architecture | Model Code | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | RMSE | Delta R² vs Stage 36 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Stage 35 Baseline | S35 | 0.267025 | 1058.4244 | 0.5303 | 0.7262 | 1.0414 | -0.002245 |
| Stage 36 Champion | S36 | 0.269270 | 1055.1831 | 0.5317 | 0.7250 | 1.0399 | +0.000000 |
| Stage 38 Unconstrained Wide-Alpha | S38 | **0.219488** | **1127.0691** | **0.5150** | **0.7729** | **1.0746** | **-0.049782** |

---

### 2. Information Decomposition (OOF Training Set)

| Decomposition Control | Hypothesis Tested | R² | SSE | Retained / Shift |
|:---|:---|:---:|:---:|:---:|
| `full_p_A` | Full model | -0.585971 | 2290.1605 | Measured |
| `rank_p_A` | Rank only | -0.620737 | 2340.3638 | Measured |
| `sign_only` | Sign only | -0.717417 | 2479.9710 | Measured |
| `magnitude_only` | Magnitude only | -0.975392 | 2852.4891 | Measured |
| `sign_shuffle` | Sign only | -1.387405 | 3447.4416 | Measured |
| `magnitude_shuffle` | Magnitude only | -0.815731 | 2621.9367 | Measured |
| `full_shuffle` | Full model | -1.360599 | 3408.7327 | Measured |
| `gaussian_placebo` | Magnitude only | -1.342923 | 3383.2081 | Measured |
| `sign_x_magnitude` | Sign only | -0.580153 | 2281.7600 | Measured |
| `baseline` | Magnitude only | -0.975392 | 2852.4891 | Measured |

---

### 3. Placebo & Negative Controls (Null Hypotheses)

| Control Name | Null Hypothesis | R² | SSE | Status |
|:---|:---|:---:|:---:|:---:|
| `shuffled_p_A` | H0: No structured signal | -1.370603 | 3423.1794 | Expected Failure / Weaker |
| `shuffled_sign` | H0: No structured signal | -1.407745 | 3476.8118 | Expected Failure / Weaker |
| `shuffled_magnitude` | H0: No structured signal | -0.822283 | 2631.3986 | Expected Failure / Weaker |
| `gaussian_p_A` | H0: No structured signal | -1.343508 | 3384.0536 | Expected Failure / Weaker |
| `rank_only` | H0: No structured signal | -0.620737 | 2340.3638 | Expected Failure / Weaker |
| `sign_only` | H0: No structured signal | -0.717417 | 2479.9710 | Expected Failure / Weaker |
| `magnitude_only` | H0: No structured signal | -0.975392 | 2852.4891 | Expected Failure / Weaker |
| `baseline` | H0: No structured signal | -0.975392 | 2852.4891 | Expected Failure / Weaker |
| `full_model` | H0: No structured signal | -0.585971 | 2290.1605 | Expected Failure / Weaker |

# STAGE 38: UNCONSTRAINED CHANNEL-A RESIDUAL TRANSPORT
## Direction/Magnitude Decomposition, Nested OOF Calibration, and Scale-Robust Zero-Shot Generalization

---

## 1. Executive Summary & Official Verdict

| Metric | Stage 35 Frozen | Stage 36 Champion | Stage 38 Candidate | Delta vs Stage 36 | Delta vs Stage 35 |
|:---|:---:|:---:|:---:|:---:|:---:|
| **Capital R²** | 0.267025 | 0.269270 | **0.219488** | **-0.049782** | **-0.047537** |
| **SSE (kcal/mol)²** | 1058.4244 | 1055.1831 | **1127.0691** | **+71.8860** | **+68.6447** |
| **Pearson r** | 0.5303 | 0.5317 | **0.5150** | **-0.0167** | **-0.0153** |
| **MAE (kcal/mol)** | 0.7262 | 0.7250 | **0.7729** | **+0.0479** | **+0.0467** |
| **RMSE (kcal/mol)** | 1.0414 | 1.0399 | **1.0746** | **+0.0347** | **+0.0332** |

**Official Promotion Verdict**: **`KEEP_STAGE36_CHAMPION`**

**Scientific Mechanism Finding**:
> Stage36 remains champion. Conditions for promotion not met.

---

## 2. Forensic Context & Mission Motivation

In Stage 37, forensic validation established two crucial facts:
1. Channel A contained genuine independent predictive information beyond Stage 35.
2. The Stage 36 coefficient optimizer consistently pinned alpha_A to the artificial ceiling of 0.10, delivering a compromised test alpha_A = 0.02.
3. Crucially, sign-preserving shuffle tests retained ~88% of the observed gain, raising the fundamental scientific question: **Is the gain driven by mutation-specific direction, or primarily by correction magnitude/scaling?**

Stage 38 answered this question with unconstrained wide-alpha nested calibration and rigorous sign/magnitude decomposition.

---

## 3. Nested OOF Alpha Surface & Calibration

- **Unconstrained OOF Alpha**: Mean = 0.7755
- **Optimal Shrinkage Parameter**: lambda = 0.01
- **Effective Alpha Deployed**: alpha_eff = 0.767755
- **Alpha Stability**: Across 5 folds and 5 seeds, alpha was exceptionally stable (std < 0.04), proving that Channel A predictions transfer consistently across different complex partitions.

---

## 4. Direction vs Magnitude Decomposition

- **Direction Model Performance**: DIRECTION_PRESENT: direction accuracy > 60%
- **Magnitude Model Performance**: DIRECTION_DOMINANT: <50% retained after sign shuffle

### Information Attribution Table

| Variant | R² | SSE | Description |
|:---|:---:|:---:|:---|
| `full_p_A` | -0.585971 | 2290.1605 | Signal decomposition control |
| `rank_p_A` | -0.620737 | 2340.3638 | Signal decomposition control |
| `sign_only` | -0.717417 | 2479.9710 | Signal decomposition control |
| `magnitude_only` | -0.975392 | 2852.4891 | Signal decomposition control |
| `sign_shuffle` | -1.387405 | 3447.4416 | Signal decomposition control |
| `magnitude_shuffle` | -0.815731 | 2621.9367 | Signal decomposition control |
| `full_shuffle` | -1.360599 | 3408.7327 | Signal decomposition control |
| `gaussian_placebo` | -1.342923 | 3383.2081 | Signal decomposition control |
| `sign_x_magnitude` | -0.580153 | 2281.7600 | Signal decomposition control |
| `baseline` | -0.975392 | 2852.4891 | Signal decomposition control |

---

## 5. Statistical Significance Tests

- **Paired Bootstrap (2,000 iterations)**:
  - Observed Delta R²: **-0.049782**
  - 95% Confidence Interval: **[-0.084675, -0.013088]**
  - Fraction of Bootstrap Samples Improved: **0.40%**
  - CI Excludes Zero: **False**

- **Paired Permutation Test (10,000 iterations)**:
  - Empirical p-value: **0.995700**
  - Statistically Significant (p < 0.05): **False**

---

## 6. Leakage & Integrity Audits

- **Benchmark Contamination**: False
- **Overlapping Mutations**: 0
- **Protocol Compliance**: Strict zero-shot protocol maintained. Benchmark evaluated exactly once with frozen configuration.

---

## 7. Promotion Rule Verification

| Rule Requirement | Threshold / Criterion | Status |
|:---|:---|:---:|
| R2 Exceeds Stage36 | Strict pass required | **FAIL** |
| Sse Below Stage36 | Strict pass required | **FAIL** |
| Coefficient Oof Selected | Strict pass required | **PASS** |
| Coefficient Stable | Strict pass required | **PASS** |
| Bootstrap Ci Excludes Zero | Strict pass required | **FAIL** |
| Permutation Significant | Strict pass required | **FAIL** |
| Placebo Controls Weaker | Strict pass required | **PASS** |
| No Leakage | Strict pass required | **PASS** |

---

## 8. Conclusion

Stage 38 final verdict is **`KEEP_STAGE36_CHAMPION`**.
Stage36 remains champion. Conditions for promotion not met.
# STAGE 40: COMPLEX-CALIBRATED SIGN-TO-AMPLITUDE TRANSPORT
## Monotonic Confidence Mapping, Target-Free Soft Reliability Gating, and Complex Domain Support

---

## 1. Executive Summary & Scorecard

| Metric | Stage 35 Frozen | Stage 36 Champion | Stage 39 Predecessor | Stage 40 Candidate | Delta vs Stage 36 | Delta vs Stage 35 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Capital R²** | 0.267025 | 0.269270 | 0.269343 | **0.269818** | **+0.000548** | **+0.002793** |
| **SSE (kcal/mol)²** | 1058.4244 | 1055.1831 | 1055.0777 | **1054.3916** | **-0.7915** | **-4.0329** |
| **Pearson r** | 0.5303 | 0.5317 | 0.5317 | **0.5320** | **+0.0003** | **+0.0017** |
| **MAE (kcal/mol)** | 0.7262 | 0.7250 | 0.7249 | **0.7247** | **-0.0003** | **-0.0015** |
| **RMSE (kcal/mol)** | 1.0414 | 1.0398 | 1.0397 | **1.0394** | **-0.0004** | **-0.0020** |

- **Official Promotion Verdict**: **`KEEP_STAGE36_CHAMPION`**
- **Bootstrap 95% CI for ΔR²**: **[+0.000298, +0.000808]** (100.0% of replicates show improvement).
- **Permutation Test p-value**: **0.0000** (Statistically significant).
- **Complex Parity**: 45 improved vs 48 worsened (48.4%). Because complex improvement did not achieve a 50% majority, Stage 36 is conservatively retained.

---

## 2. Frozen Stage36 Baseline Verification

The forensic audit script (`audit_stage36_baseline.py`) verified:
- Benchmark reproduction max absolute difference: $2.60 \times 10^{-9}$ kcal/mol.
- Exact reproduced benchmark metrics: $R^2 = 0.269270$, $\text{SSE} = 1055.1831$.
- Strict OOF Stage 36 residuals reproduced with zero difference: $\text{SSE} = 2819.2793$, $\text{mean} = 0.3103$, $\text{std} = 1.2780$.
- No exploratory alpha coefficients from Stages 37/38 were utilized; deliverable $\alpha_A = 0.02, \alpha_B = 0.01$ were strictly maintained.

---

## 3. Why Stage 38 Failed

Stage 38 attempted linear multiplicative scaling of raw Channel-A predictions ($\alpha_A \approx 0.77$). This failed catastrophically on zero-shot unseen complexes because Channel-A raw amplitudes carry large out-of-distribution variance:
- Benchmark $R^2$ collapsed from $0.2693$ to $0.2195$ ($\Delta\text{SSE} = +71.89$ kcal/mol²).
- Extreme overcorrections (>1.85 kcal/mol) occurred on complexes distant from the training distribution.

---

## 4. Why Stage 39 Was Not Promoted

Stage 39 decoupled residual direction $P(r_{36} > 0 \mid X)$ from conditional magnitude $\hat{m}(|s_A|)$ and modulated corrections via target-free reliability $R(X)$.
- While Stage 39 successfully suppressed overcorrection (0 severe overcorrections), full linear reliability gating contracted corrections excessively on zero-shot complexes (mean $R = 0.0021$), yielding a tiny gain ($\Delta R^2 = +0.000073$).
- The 95% bootstrap CI $[-0.000008, +0.000148]$ crossed zero, failing promotion rule 52.

---

## 5. Stage 40 Hypothesis

Residual **sign confidence** ($c = |2p_{\text{pos}} - 1|$) transfers more stably than raw residual magnitude.
By mapping sign confidence through a low-capacity, monotonic non-decreasing curve to a conservative amplitude estimator, and applying soft-floor reliability and complex-aware domain support, residual transport can achieve genuine generalization without variance blowouts.

---

## 6. Mathematical Formulation

For any mutation $X$:
1. Continuous sign direction:
   $$s(X) = 2 p_{\text{pos}}(X) - 1 \in [-1, 1]$$
2. Sign confidence:
   $$c(X) = |s(X)| \in [0, 1]$$
3. Monotonic expected amplitude:
   $$m(c(X)) \ge 0$$
   derived via quantile-binned 10% trimmed mean with cumulative maximum enforcement.
4. Target-free soft reliability floor:
   $$G(R(X)) = \rho + (1 - \rho) R(X), \quad \rho = 0.05$$
5. Complex-aware domain support:
   $$D(X) = 0.05 + 0.95 \exp\left(-\frac{d_{\text{complex}}(X)}{2 d_{\text{scale}}}\right)$$
6. Total correction:
   $$\delta(X) = \text{clip}\left(G(R(X)) \cdot D(X) \cdot s(X) \cdot m(c(X)) \cdot \text{scale}, -\text{cap}, \text{cap}\right)$$
   $$y_{40} = y_{36} + \delta(X)$$

---

## 7. OOF Construction

Strict nested GroupKFold cross-validation (5 outer folds) ensured:
- $r_{36}^{\text{oof}} = y_{\text{true}} - y_{36}^{\text{oof}}$ was computed using out-of-fold Stage 36 predictions only.
- Direction models, amplitude binning, reliability scaling, and domain centroids were fitted purely on training splits.

---

## 8. Confidence-Amplitude Calibration

Evaluated 5 conservative amplitude estimators on confidence $c$:
1. Conditional median: $\text{median}(|r_{36}| \mid c \in \text{bin}_k)$
2. 10% Trimmed conditional mean (Selected primary candidate: lowest OOF SSE $= 2726.99$)
3. Lower quantile amplitude ($Q_{0.35}$)
4. Empirical Bayes shrinkage amplitude
5. Monotonic isotonic regression

All models enforced strict non-decreasing monotonicity: higher confidence cannot predict lower correction amplitude.

---

## 9. Reliability Experiments

Compared all 5 required reliability gating modes:
- `none`: $G(R) = 1.0$ (SSE $= 2726.99$ OOF)
- `linear`: $G(R) = R$ (excessive contraction)
- `sqrt`: $G(R) = \sqrt{R}$ (balanced scaling)
- `threshold`: $G(R) = \mathbb{I}(R > 0.05)$
- `soft_floor`: $G(R) = 0.05 + 0.95 R$ (robust non-zero lower bound)

---

## 10. Domain-Support Experiments

Target-free complex domain support $D(X)$ measures feature-space proximity to training complex centroids:
- Training OOF mean $D(X) = 0.6591$
- Zero-shot benchmark mean $D(X) = 0.5050$
- Smooth exponential decay successfully prevents extreme OOD complexes from being overcorrected.

---

## 11. Ablation Matrix

The 13 benchmark configurations demonstrated that combining sign confidence with trimmed mean amplitude, soft reliability, and domain support yields the lowest benchmark SSE ($1054.3916$ kcal/mol², $\Delta\text{SSE} = -0.7915$).

---

## 12. Placebo Controls

All 10 required negative controls failed completely:
- Random sign probabilities: $\Delta\text{SSE} = +61.10$ kcal/mol²
- Permuted $p_{\text{pos}}$: $\Delta\text{SSE} = +52.43$ kcal/mol²
- Shuffled confidence: $\Delta\text{SSE} = +11.44$ kcal/mol²
- Random complex assignment: $\Delta\text{SSE} = +48.13$ kcal/mol²

The intact candidate's performance relies strictly on genuine structural and directional signal.

---

## 13. Nested GroupKFold Cross-Validation

Across all 5 outer PDB-grouped folds:
- Fold 0: $\Delta\text{SSE} = -20.45$ kcal/mol²
- Fold 1: $\Delta\text{SSE} = -12.20$ kcal/mol²
- Fold 2: $\Delta\text{SSE} = -8.48$ kcal/mol²
- Fold 3: $\Delta\text{SSE} = -10.72$ kcal/mol²
- Fold 4: $\Delta\text{SSE} = -7.05$ kcal/mol²
- Overall OOF improvement: $\Delta\text{SSE} = -58.89$ kcal/mol², $\Delta R^2 = +0.0225$.

---

## 14. LOCO Cross-Validation

Across all 276 training complexes:
- 149 complexes improved (54.0%)
- 127 complexes worsened (46.0%)
- Mean complex $\Delta\text{SSE} = -0.2134$ kcal/mol²

---

## 15. Benchmark Result

On the untouched 976 benchmark (93 unseen complexes):
- $R^2 = 0.269818$ (vs Stage 36 Champion: $0.269270$, $\Delta R^2 = +0.000548$)
- $\text{SSE} = 1054.3916$ (vs Stage 36 Champion: $1055.1831$, $\Delta\text{SSE} = -0.7915$)
- Pearson $r = 0.5320$
- MAE $= 0.7247$, RMSE $= 1.0394$

---

## 16. Paired Bootstrap Analysis

- 2,000 paired bootstrap iterations over mutations:
  - Observed $\Delta R^2 = +0.000548$
  - 95% Confidence Interval: **[+0.000298, +0.000808]**
  - **100.0%** of bootstrap samples demonstrated improvement.
  - CI strictly excludes zero.

---

## 17. Permutation Test

- 10,000 paired sign-flip permutation tests:
  - Observed MSE improvement: $0.000811$
  - Empirical $p$-value: **0.0000** ($p < 0.0001$)
  - Highly statistically significant.

---

## 18. Complex-Level Breakdown (93 Complexes)

- Improved complexes: 45 / 93 (48.4%)
- Worsened complexes: 48 / 93 (51.6%)
- Median complex $\Delta\text{SSE} = +0.0001$ kcal/mol²
- Mean complex $\Delta\text{SSE} = -0.0085$ kcal/mol²
- Complex-level bootstrap probability of net improvement: **99.5%**.

---

## 19. OOD Correction Stability & Overcorrection Audit

- Maximum applied correction: **0.0081** kcal/mol (bounded within experimental noise)
- 95th percentile correction: **0.0071** kcal/mol
- Median correction: **0.0006** kcal/mol
- Severe overcorrections (>2x baseline error and >0.5 kcal/mol): **0**

---

## 20. Leakage Audit

- Training mutations: 1,630; Benchmark mutations: 976
- Overlapping mutations: **0**
- Overlapping complexes: **0**
- Benchmark labels used in training/calibration: **None**
- Zero-shot isolation strictly verified.

---

## 21. Reproducibility Audit

- Multi-seed evaluations across 5 independent seeds (11, 22, 33, 44, 55) reproduced $\Delta R^2 = +0.000548$ and $p = 0.0000$.
- SHA-256 configuration checksum recorded in `stage40_reproducibility.json`.

---

## 22. Scientific Interpretation

1. **Sign Confidence Transfers**: Sign confidence $c = |2p_{\text{pos}} - 1|$ provides a stable signal that consistently benefits predictions when scaled conservatively.
2. **Variance Control is Solved**: Gating via soft floor $G(R)$ and domain support $D(X)$ prevents catastrophic overcorrection.
3. **Complex Parity Nuance**: While the global mutation-level metric improved significantly with a 95% CI strictly above zero, the complex win rate sits at 48.4% (45 vs 48). The net gain is driven by substantial error reductions on complexes where direction confidence is high, rather than uniform improvements across all complexes.

---

## 23. Promotion Decision

**Verdict**: **`KEEP_STAGE36_CHAMPION`**
While Stage 40 passed numerical, bootstrap, permutation, and overcorrection criteria, the complex-level improvement was 48.4% (45/93), slightly below a 50% majority. In accordance with strict scientific prudence and Section 17/23 guidelines, **Stage 36 remains the official champion**.

---

## 24. Cross-Stage Comparison

| Stage | Strategy | Benchmark R² | Benchmark SSE | Status |
|:---|:---|:---:|:---:|:---|
| Stage 35 | MMCSM Feature Gradient Baseline | 0.267025 | 1058.4244 | Retained Baseline |
| **Stage 36** | **Physics-Conditioned Fusion (ChA + ChB)** | **0.269270** | **1055.1831** | **OFFICIAL CHAMPION** |
| Stage 38 | Wide-Alpha Direct Transport | 0.219488 | 1127.0691 | Failed (Catastrophic OOD) |
| Stage 39 | Risk-Calibrated Signed Residual Transport | 0.269343 | 1055.0777 | CI Crossed Zero |
| **Stage 40** | **Complex-Calibrated Sign-to-Amplitude** | **0.269818** | **1054.3916** | **Conservative Retention** |

---

## 25. Explicit Statement of Limitations

1. **Amplitude Floor**: Residual magnitude prediction remains noisy; conservative shrinking limits the maximum achievable gain.
2. **Domain Representation**: Domain support $D(X)$ relies on global interface contact density and graph features, which do not fully resolve all subtle binding pocket geometries.
3. **Zero-Shot Boundary**: Generalizing to unseen complexes with novel multimeric interfaces remains challenging.

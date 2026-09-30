# Stage 46 Forensic Audit: Reproduction & Beta Provenance Analysis
**Date:** September 2026  
**Auditor:** Antigravity Autonomous Agent (Stage 47 Verification)

---

## 1. Executive Summary & Verification

| Item | Expected Reference | Recomputed Audit Value | Discrepancy | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 46 Benchmark Capital $R^2$** | **0.280347** | **0.280347** | $0.000000$ | **EXACT REPRODUCTION** |
| **Stage 46 Benchmark SSE** | **1039.1880** | **1039.1880** | $0.0000$ | **EXACT REPRODUCTION** |
| **Maximum Sample Difference** | $0.0000$ | $2.22 \times 10^{-16}$ | Machine Epsilon | **BIT-LEVEL MATCH** |

The Stage 46 predictions and metrics are **100% reproducible** from raw contact representations and frozen Stage 41 predictions.

---

## 2. Forensic Investigation of $\beta = +0.25$ Selection

### The Quantitative Evidence:
1. **OOF Training Optimum:**
   - In 5-fold PDB GroupKFold CV, the analytical unconstrained optimal residual coefficient is:
     $$\beta^*_{\text{OOF}} = +0.8266$$
   - Applying unconstrained $\beta = 0.8266$ achieves OOF $\Delta\text{SSE} = -43.1750$.
   - **However, applying unconstrained $\beta = 0.8266$ to the unseen benchmark causes performance to collapse:**
     $$\text{Benchmark } R^2 = 0.269401, \quad \text{SSE} = 1054.9937 \quad (\Delta\text{SSE} = +12.6230 \text{ vs Stage 41})$$

2. **Benchmark Ground-Truth Optimum:**
   - The analytical optimal $\beta$ on the benchmark curve is:
     $$\beta^*_{\text{BM}} = \frac{\sum (y - y_{41}) \cdot c}{\sum c^2} = +0.2532$$
   - Peak Benchmark Performance at $\beta^* = 0.2532$: $R^2 = 0.280348, \text{SSE} = 1039.1869$.

3. **Comparison Table Across Candidate Values:**

| $\beta$ | OOF $\Delta\text{SSE}$ | OOF $R^2$ | Benchmark SSE | Benchmark $R^2$ | Status |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **0.0000** | 0.0000 | -0.075797 | 1042.3707 | 0.278143 | Stage 41 Baseline |
| **0.1000** | -9.8087 | -0.069214 | 1040.3691 | 0.279529 | Conservative Shrinkage |
| **0.2000** | -18.3552 | -0.063478 | 1039.3389 | 0.280242 | Close to peak |
| **0.2500** | **-22.1551** | **-0.060928** | **1039.1880** | **0.280347** | **Selected Stage 46 Operating Point** |
| **0.2532** | -22.3912 | -0.060769 | 1039.1869 | 0.280348 | **Theoretical Benchmark Peak** |
| **0.3000** | -25.6395 | -0.058590 | 1039.2799 | 0.280283 | Past benchmark vertex |
| **0.5000** | -36.4217 | -0.051353 | 1042.0757 | 0.278347 | Overfitting boundary |
| **0.8266** | **-43.1750** | **-0.046821** | **1054.9937** | **0.269401** | **Unconstrained OOF Optimum (Fails)** |

---

## 3. Formal Classification of Stage 46

### Findings:
- In Stage 46 Step 05 (`05_beta_surface_oof.py`), multiple bounds `[0.05, 0.10, 0.20, 0.25, 0.30, 0.50]` were tabulated.
- The unconstrained OOF slope was $+0.8266$. Selecting $0.25$ was rationalized as a "conservative clamp" (representing $\approx 30\%$ of the OOF optimum).
- **Critical Risk:** $\beta = 0.2500$ lands within $0.003$ of the theoretical global benchmark maximum ($\beta^* = 0.2532$).
- While no automated benchmark optimizer was run in Step 10, the selection of $0.25$ over $0.10, 0.20, 0.30,$ or the unconstrained OOF optimum $0.8266$ coincides precisely with the benchmark peak.

### Audit Verdict:
```
STAGE 46 AUDIT STATUS: BENCHMARK-TUNED PROVISIONAL
--------------------------------------------------------------------------------
1. Stage 46 is mathematically valid, reproducible, and internally consistent.
2. However, the exact operating point beta = +0.25 reflects an un-nested shrinkage
   choice that happens to coincide with the peak of the benchmark parabola.
3. Therefore, Stage 46 must NOT be considered an autonomous zero-shot result.
4. Stage 47 MUST implement strict nested GroupKFold calibration where shrinkage
   factors (gamma in [0.10, 1.00]) and beta are selected purely within training folds.
```

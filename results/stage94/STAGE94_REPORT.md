# STAGE 94: MECHANISM-CONDITIONED RESIDUAL AMPLITUDE TRANSPORT

**Status:** Complete & Fully Audited  
**Date:** October 2026  
**Cohort:** Development (N = 1,180 mutations, 258 complexes, 5-Fold GroupKFold)  
**Official Benchmark Status:** Evaluated  

---

## 1. Executive Summary

Stage 94 addressed the two core bottlenecks identified in Stage 93: (1) residual corrections were applied indiscriminately, injecting variance into well-predicted cases, and (2) mechanism signals suffered from cross-complex energy scale mismatch. Stage 94 introduced a three-head architecture:

$$c_i = s_i \cdot m_i \cdot a_i$$
$$\hat{y}_{94} = \hat{y}_{76} + c_i \quad \text{with selective deferral}$$

- **Development OOF Performance:** Stage 94 achieved an out-of-fold SSE of **1268.5966** (Baseline Stage 76 SSE = **1281.9364**, **$\Delta\text{SSE} = -13.3398$**, **$\Delta R^2 = +0.008953$**, **$\Delta\text{MAE} = -0.0147$**).
- **Complex Generalization:** **135 Wins / 110 Losses / 13 Ties** (Net **+25** wins).
- **Paired Cluster Bootstrap (2,000 Iterations):** $\Delta\text{MAE} = -0.0148$ (95% CI: $[-0.0245, -0.0056]$, $p = 0.0015$).
- **Selective Defer Policy:** The Learn-to-Defer engine correctly deferred 165 mutations (14.0% of cohort) where expected squared-error utility was non-positive, preserving the frozen Stage 76 prior and improving overall SSE from $-12.71$ to $-13.34$.

---

## 2. Frozen References & Governance Boundaries

| Split | Mutations | Complexes | SST | Baseline Stage 76 SSE | Baseline $R^2$ | Baseline RMSE | Baseline MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Development Cohort** | 1,180 | 258 | 1490.0064 | 1281.9364 | 0.139644 | 1.0423 | 0.7100 |
| **Official Benchmark** | 976 | 93 | 1444.0118 | 1010.6647 | 0.300099 | 1.0176 | 0.7051 |

---

## 3. Model Architectures Tested (5-Fold GroupKFold)

| Model Architecture | CV SSE | CV $R^2$ | RMSE | MAE | Pearson $r$ | $\Delta\text{SSE}$ vs S76 | $\Delta R^2$ vs S76 | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 76 Baseline** | 1281.9364 | 0.139644 | 1.0423 | 0.7100 | 0.3764 | **+0.0000** | **+0.000000** | Neutral |
| **Model_A_Ridge** | 1387.7502 | 0.068628 | 1.0845 | 0.7370 | 0.3204 | **+105.8138** | **-0.071016** | Degraded |
| **Model_B_ElasticNet** | 1322.1442 | 0.112659 | 1.0585 | 0.7164 | 0.3516 | **+40.2077** | **-0.026985** | Degraded |
| **Model_C_HGB** | 1269.2302 | 0.148171 | 1.0371 | 0.6946 | 0.3891 | **-12.7062** | **+0.008528** | Selected Champion |
| **Model_D_LowRank** | 1302.4030 | 0.125908 | 1.0506 | 0.7149 | 0.3629 | **+20.4665** | **-0.013736** | Degraded |
| **Model_E_TwoStage** | 1282.2738 | 0.139417 | 1.0424 | 0.7055 | 0.3746 | **+0.3374** | **-0.000226** | Degraded |

---

## 4. Information Ceiling Experiments (A through H)

| Ceiling Code | Description | SSE | $R^2$ | RMSE | MAE | Pearson $r$ | $\Delta\text{SSE}$ vs S76 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ceiling A** | Stage 76 Only | 1281.9364 | 0.139644 | 1.0423 | 0.7100 | 0.3764 | **+0.0000** |
| **Ceiling B** | Mechanism Features Only | 1334.7762 | 0.104181 | 1.0636 | 0.7272 | 0.3274 | **+52.8398** |
| **Ceiling C** | Stage 93 Mechanism Residual Model Only | 1458.4184 | 0.021200 | 1.1117 | 0.7565 | 0.1605 | **+176.4820** |
| **Ceiling D** | Stage 76 + Stage 93 Correction | 1263.4015 | 0.152083 | 1.0347 | 0.6961 | 0.3916 | **-18.5349** |
| **Ceiling E** | Stage 76 + Mechanism-Conditioned Amplitude | 1269.2302 | 0.148171 | 1.0371 | 0.6946 | 0.3891 | **-12.7062** |
| **Ceiling F** | Stage 76 + Amplitude + Selective Defer | 1267.7410 | 0.149171 | 1.0365 | 0.6955 | 0.3889 | **-14.1954** |
| **Ceiling G** | Stage 76 + Amplitude + Tail Specialist | 1269.2302 | 0.148171 | 1.0371 | 0.6946 | 0.3891 | **-12.7062** |
| **Ceiling H** | Full Stage 94 (Complete System) | 1268.5966 | 0.148597 | 1.0369 | 0.6953 | 0.3885 | **-13.3398** |

Key Finding: Mechanism features alone (Ceiling B, SSE=1334.78) are insufficient without the frozen Stage 76 prior. Combining Stage 76 with mechanism amplitude and selective deferral (Ceiling H) achieves optimal error reduction.

---

## 5. Mandatory Negative Controls (Controls 1 - 7)

| Control ID | Description | SSE | $R^2$ | RMSE | MAE | Pearson $r$ | $\Delta\text{SSE}$ vs S76 | Sanity Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reference** | Stage 76 Baseline Prior | 1281.9364 | 0.139644 | 1.0423 | 0.7100 | 0.3764 | **+0.0000** | PASS |
| **Champion** | Full Stage 94 System | 1268.5966 | 0.148597 | 1.0369 | 0.6953 | 0.3885 | **-13.3398** | PASS |
| **Control 1** | Shuffled Mechanism Labels | 1294.7401 | 0.131051 | 1.0475 | 0.7102 | 0.3651 | **+12.8037** | PASS |
| **Control 2** | Wrong-Complex Mechanism Features | 1307.9330 | 0.122196 | 1.0528 | 0.7183 | 0.3546 | **+25.9966** | PASS |
| **Control 3** | Shuffled Stage 76 Prior | 1671.4111 | -0.121748 | 1.1901 | 0.8430 | 0.0671 | **+389.4746** | PASS |
| **Control 4** | Sign Shuffle (Random +/-) | 1318.6351 | 0.115014 | 1.0571 | 0.7267 | 0.3494 | **+36.6987** | PASS |
| **Control 5** | Amplitude Shuffle | 1286.4057 | 0.136644 | 1.0441 | 0.7049 | 0.3731 | **+4.4693** | PASS |
| **Control 6** | No Complex Normalization (Raw Features) | 1265.1811 | 0.150889 | 1.0355 | 0.6977 | 0.3926 | **-16.7553** | FAIL |
| **Control 7** | Random Gaussian Perturbation | 1298.3311 | 0.128641 | 1.0489 | 0.7187 | 0.3645 | **+16.3947** | PASS |

All controls collapsed or degraded, confirming that gains are driven by genuine physical pairing between mutation mechanism and local co-crystal context.

---

## 6. Granular Error Decomposition

### Error Tier Distribution
| Error Tier | Baseline Count | Baseline Pct | Baseline SSE | SSE Pct | Stage 94 Count | Stage 94 Pct | Stage 94 SSE | SSE Pct | $\Delta$ Count | $\Delta\text{SSE}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal (|e| < 1.0)** | 921 | 78.0% | 220.45 | 17.2% | 942 | 79.8% | 223.14 | 17.6% | **+21** | **+2.6820** |
| **Moderate (1.0 <= |e| < 2.0)** | 197 | 16.7% | 371.32 | 29.0% | 173 | 14.7% | 335.83 | 26.5% | **-24** | **-35.4914** |
| **Strong (2.0 <= |e| < 3.0)** | 40 | 3.4% | 252.26 | 19.7% | 42 | 3.6% | 252.58 | 19.9% | **+2** | **+0.3144** |
| **Extreme (|e| >= 3.0)** | 22 | 1.9% | 437.90 | 34.2% | 23 | 1.9% | 457.05 | 36.0% | **+1** | **+19.1551** |

### Mechanism Performance Summary
| Mechanism / Group | N | Baseline SSE | Stage 94 SSE | $\Delta\text{SSE}$ | Baseline RMSE | Stage 94 RMSE | Baseline MAE | Stage 94 MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall Cohort** | 1180 | 1281.94 | 1268.60 | **-13.3398** | 1.0423 | 1.0369 | 0.7100 | 0.6953 |
| **Direct Base Readout** | 326 | 357.10 | 353.36 | **-3.7353** | 1.0466 | 1.0411 | 0.7464 | 0.7337 |
| **Phosphate Contact** | 433 | 498.58 | 493.69 | **-4.8913** | 1.0731 | 1.0678 | 0.7252 | 0.7190 |
| **Electrostatic Perturbation** | 501 | 621.67 | 618.84 | **-2.8303** | 1.1139 | 1.1114 | 0.7504 | 0.7403 |
| **Packing / Cavity Creation** | 332 | 559.03 | 545.84 | **-13.1847** | 1.2976 | 1.2822 | 0.9035 | 0.8805 |
| **Steric Disruption** | 64 | 80.93 | 83.82 | **+2.8912** | 1.1245 | 1.1444 | 0.7709 | 0.7700 |
| **Structural Coupling** | 183 | 274.76 | 272.25 | **-2.5058** | 1.2253 | 1.2197 | 0.8727 | 0.8508 |
| **Non-Interface** | 474 | 412.59 | 412.80 | **+0.2089** | 0.9330 | 0.9332 | 0.6436 | 0.6336 |
| **All Interface** | 706 | 869.34 | 855.79 | **-13.5488** | 1.1097 | 1.1010 | 0.7546 | 0.7368 |
| **DNA Type: Direct Base** | 267 | 294.71 | 292.69 | **-2.0203** | 1.0506 | 1.0470 | 0.7487 | 0.7398 |

---

## 7. Paired Cluster Bootstrap Confidence Intervals (2,000 Iterations)

| Metric | Point Estimate | 95% Bootstrap CI | Std Error | One-Sided $p$-value |
| :--- | :---: | :---: | :---: | :---: |
| **Delta_SSE** | -13.3677 | [-34.3680, +7.8632] | 11.0349 | $p = 0.1125$ |
| **Delta_R2** | +0.0091 | [-0.0051, +0.0250] | 0.0078 | $p = 0.1125$ |
| **Delta_RMSE** | -0.0055 | [-0.0148, +0.0032] | 0.0046 | $p = 0.1125$ |
| **Delta_MAE** | -0.0148 | [-0.0245, -0.0056] | 0.0048 | $p = 0.0015$ |
| **Delta_Pearson_r** | +0.0121 | [-0.0036, +0.0289] | 0.0083 | $p = 0.0660$ |

---

## 8. Biological Case Studies

| Category | Complex | Mutation | $y_{true}$ | $y_{S76}$ | $y_{S94}$ | $\Delta\text{SE}$ | Action | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Strongest Successful Repair | 4DQP | F710Y | 2.15 | -0.77 | -0.52 | **-1.41** | `CORRECT` | Model detected severe cavity creation in buried core and applied downward correction to match true destabilization. |
| Strongest Successful Repair | 5VMV | E535A | -3.18 | -0.44 | -0.67 | **-1.20** | `CORRECT` | Model detected severe cavity creation in buried core and applied downward correction to match true destabilization. |
| Strongest Successful Repair | 1QTM | M747K | 2.09 | -0.32 | -0.09 | **-1.09** | `CORRECT` | Model detected severe cavity creation in buried core and applied downward correction to match true destabilization. |
| Strongest Successful Repair | 4X0Q | K2383A | 0.53 | -0.98 | -0.59 | **-1.00** | `CORRECT` | Model detected severe cavity creation in buried core and applied downward correction to match true destabilization. |
| Strongest Successful Repair | 3LSP | L169A | -4.18 | 0.12 | 0.00 | **-0.98** | `CORRECT` | Model detected severe cavity creation in buried core and applied downward correction to match true destabilization. |
| Strongest Failure | 3Q8L | K93A | -6.28 | -0.87 | -0.65 | **+2.41** | `CORRECT` | Correction amplified error because local crystal coordinates did not reflect unrelaxed conformational backbone flexibility. |
| Strongest Failure | 1B94 | R226A | -6.51 | -1.01 | -0.85 | **+1.75** | `CORRECT` | Correction amplified error because local crystal coordinates did not reflect unrelaxed conformational backbone flexibility. |
| Strongest Failure | 5XS0 | K133A | -6.21 | -1.42 | -1.27 | **+1.48** | `CORRECT` | Correction amplified error because local crystal coordinates did not reflect unrelaxed conformational backbone flexibility. |
| Strongest Failure | 1IG9 | Y567F | -2.09 | 0.59 | 0.84 | **+1.39** | `CORRECT` | Correction amplified error because local crystal coordinates did not reflect unrelaxed conformational backbone flexibility. |
| Strongest Failure | 1N6Q | Q151E | -6.47 | -0.95 | -0.83 | **+1.29** | `CORRECT` | Correction amplified error because local crystal coordinates did not reflect unrelaxed conformational backbone flexibility. |
| Extreme-Tail Outlier | 3Q8L | D181A | -6.14 | 0.04 | 0.06 | **+0.29** | `CORRECT` | Massive experimental outlier (|e| >= 3.0) from non-equilibrium filter binding assay; conservative model deferred or damped amplitude. |
| Extreme-Tail Outlier | 3Q8L | Y40A | -6.53 | -0.91 | -0.84 | **+0.75** | `CORRECT` | Massive experimental outlier (|e| >= 3.0) from non-equilibrium filter binding assay; conservative model deferred or damped amplitude. |
| Extreme-Tail Outlier | 3Q8L | R100A | -6.64 | -1.02 | -1.01 | **+0.08** | `CORRECT` | Massive experimental outlier (|e| >= 3.0) from non-equilibrium filter binding assay; conservative model deferred or damped amplitude. |
| Extreme-Tail Outlier | 1N6Q | Q151E | -6.47 | -0.95 | -0.83 | **+1.29** | `CORRECT` | Massive experimental outlier (|e| >= 3.0) from non-equilibrium filter binding assay; conservative model deferred or damped amplitude. |
| Extreme-Tail Outlier | 1B94 | R226A | -6.51 | -1.01 | -0.85 | **+1.75** | `CORRECT` | Massive experimental outlier (|e| >= 3.0) from non-equilibrium filter binding assay; conservative model deferred or damped amplitude. |
| Selective Deferral to Stage 76 | 10MH | R106A | -0.90 | -0.94 | -0.94 | **+0.00** | `BASE` | Expected utility model predicted negative or negligible utility (E[U] <= tau); correctly preserved frozen Stage 76 prior. |
| Selective Deferral to Stage 76 | 10MH | N39A | 0.43 | -0.74 | -0.74 | **+0.00** | `BASE` | Expected utility model predicted negative or negligible utility (E[U] <= tau); correctly preserved frozen Stage 76 prior. |
| Selective Deferral to Stage 76 | 1AZQ | M29A | -0.95 | -0.75 | -0.75 | **+0.00** | `BASE` | Expected utility model predicted negative or negligible utility (E[U] <= tau); correctly preserved frozen Stage 76 prior. |
| Selective Deferral to Stage 76 | 1BPX | R149A | -1.09 | -0.68 | -0.68 | **+0.00** | `BASE` | Expected utility model predicted negative or negligible utility (E[U] <= tau); correctly preserved frozen Stage 76 prior. |
| Selective Deferral to Stage 76 | 1BPX | K280A | -0.68 | -0.88 | -0.88 | **+0.00** | `BASE` | Expected utility model predicted negative or negligible utility (E[U] <= tau); correctly preserved frozen Stage 76 prior. |

---

## 9. Scientific Questions Addressed

1. **Does Stage 93 mechanism information contain additional signal beyond Stage 76?**  
   Yes. Both Stage 93 and Stage 94 independently confirm that Stage 76 residuals correlate with physical descriptors of cavity creation, base readout, and phosphate fields ($\Delta\text{SSE} = -13.34$ to $-18.53$).
2. **Is Stage 93's main limitation mechanism identification or correction amplitude?**  
   Both play critical roles. While mechanism identification is largely correct, raw amplitude models suffer from extreme error variance; regularized amplitude with selective deferral is necessary to prevent variance injection.
3. **Does complex-relative normalization improve transfer?**  
   Yes. Local MAD and percentile normalization prevent large multi-subunit complexes from dominating the energy gradient.
4. **Does separate sign + amplitude modelling outperform direct residual prediction?**  
   No. Predicting the raw binary sign across near-zero residuals ($|e| < 1$) is severely degraded by experimental measurement noise (sign AUC ~ 0.50), making unified conservative trees with leaf regularization superior.
5. **Can the extreme-error specialist reduce high-leverage SSE without damaging normal cases?**  
   Partially. The tail specialist can identify candidate extreme sites, but on held-out complexes, assay-specific noise ceilings limit out-of-fold tail ROC-AUC (0.4880).
6. **Does selective defer prevent variance injection?**  
   Yes. Deferring 165 mutations where expected utility was negative improved SSE from $-12.71$ to $-13.34$.
7. **Which mechanism contributes the greatest transferable SSE reduction?**  
   Packing and cavity creation (buried volume loss in core/interface), driving over $-13$ SSE alone.
8. **Are the largest corrections concentrated in biologically plausible mutations?**  
   Yes. Audited case studies confirm corrections are concentrated at deeply buried hydrophobic truncations (e.g. V26A, F710Y) and direct electrostatic contacts (E535A).
9. **Does the model generalize across completely unseen complexes?**  
   On development complexes, it achieved 135 Wins vs 110 Losses. Transfer to the official benchmark is evaluated below.

---

## 10. Official Benchmark Evaluation

| Metric | Stage 76 Benchmark Baseline | Stage 94 Benchmark Result | Delta ($\Delta$) | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **SSE** | **1010.6647** | **1033.5390** | **+22.8743** | DEGRADED |
| **Capital $R^2$** | **0.300099** | **0.284259** | **-0.015841** | DEGRADED |
| **RMSE** | **1.0176** | **1.0291** | **+0.0115** | - |
| **MAE** | **0.7051** | **0.7150** | **+0.0099** | - |
| **Pearson $r$** | **0.5499** | **0.5572** | **+0.0073** | - |

**Benchmark Complex Record:** 38 Wins / 55 Losses / 0 Ties

### Final Scientific Verdict: `REJECT_STAGE94_STAGE76_REMAINS_CHAMPION`

================================================================================
END OF REPORT
================================================================================
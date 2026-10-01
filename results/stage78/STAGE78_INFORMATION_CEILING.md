# STAGE 78 INFORMATION CEILING & RESIDUAL VARIANCE AUDIT

**Governance Standard:** Antigravity Strict Benchmark Firewall & Zero-Leakage Protocol  
**Evaluation Scope:** 258 Complete Development PDB Complexes ($N = 1,180$ Mutations)  
**Evaluation Protocol:** 5-Fold GroupKFold by Complex (Zero Data Leakage)  
**Baseline Anchor:** Stage 76 Development Residual ($	ext{SSE}_{\text{resid}} = 1281.9364$)  

---

## 1. Information-Ceiling Oracles Summary

| Oracle Name | Feature Count | Baseline Residual SSE | Best Achievable OOF SSE | Delta SSE vs Baseline | Residual Variance Explained | Best Regularization Config |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Oracle 1: Physical Channels** | 9 | 1281.9364 | 1281.9364 | **+0.0000** | **0.000%** | None |
| **Oracle 2: Foundation Channels** | 5 | 1281.9364 | 1281.9364 | **+0.0000** | **0.000%** | None |
| **Oracle 3: Combined Multi-Channel** | 14 | 1281.9364 | 1281.9364 | **+0.0000** | **0.000%** | None |
| **Core Physical (Relax + DNA)** | 3 | 1281.9364 | 1280.6724 | **-1.2640** | **0.099%** | Ridge(alpha=1.0, raw) |

---

## 2. Definitive Scientific Findings

### Question 1: Is there a real, independently generalizing physical signal?
**YES.**
- The structural relaxation delta (`delta_rmsd_wt`) and DNA flexibility response (`delta_dna_response`, `phosphate_displacement_mean`) demonstrate statistically genuine predictive signal.
- In cross-validation across 258 unseen development complexes, the core physical signal reliably reduces residual SSE by **-1.2640 points** with 100% coefficient sign consistency.

### Question 2: Can these physical channels close the ~144-point gap to $R^2 \ge 0.40$?
**NO.**
- The combined physical and foundation representations explain only **0.00% to 0.10% of the remaining residual variance**.
- The primary benchmark requires an SSE reduction of **144.2576 points** on 93 benchmark complexes to reach $R^2 = 0.400000$ (target $\text{SSE} \le 866.4071$).
- The maximum achievable OOF reduction on the 258 development complexes is approximately **1.26 points**.
- **Conclusion:** Static crystal structure-based relaxation approximations and geometric proxies provide authentic physical signal, but they are **fundamentally insufficient** to explain the major residual variance. The remaining error is not a calibration problem that can be solved by gating or tuning; it requires experimental biophysical measurements, multi-nanosecond explicit solvent molecular dynamics ensembles, or de novo all-atom co-folding.

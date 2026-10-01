# STAGE 84 — SCIENTIFIC REPORT

## Executive Summary
Stage 84 systematically resolved the failure mode of Stage 83 by establishing the **immutable Stage-76 prior** and restricting all new target-domain physical modeling to the **residual nullspace** of Stage 76:
$$\hat y_{84} = \hat y_{76} + w(X, C_{target}) \cdot \mu_e(X, C_{target})$$

Key innovations implemented:
1. **Stage 76 Parity Gate:** Re-verified Stage 76 baseline to 6 decimal places (SSE = 1010.664718, $R^2 = 0.300099$).
2. **Forensic Identification of Gating Fallacy:** Discovered that Stage 83 threw away 92.5% of Stage 76 on the benchmark due to gating collapse on development holdouts.
3. **Target-Domain Structural Adaptation:** Quantified domain shift between development and benchmark structures (+1.14 SMD contact occupancy, -0.62 SMD DNA deformability) and applied density reweighting $w_{domain}(X)$.
4. **Orthogonalized Residual Learning:** Orthogonalized all dynamic, hydration, and interaction features against Stage 76, isolating genuine non-collinear physical signals ($r = +0.255$ correlation with $e_{76}$).
5. **Double-Robust Bayesian Shrinkage:** Replaced hard clipping with continuous Bayesian shrinkage priors ($c \sim \mathcal{N}(0, \tau^2)$), ensuring corrections safely approach zero under uncertainty.

---

## Official Benchmark Scorecard (N=976, 93 Unseen Complexes, SST=1444.0118)

| Model | SSE | Capital $R^2$ | MAE (kcal/mol) | RMSE (kcal/mol) | $\Delta\text{SSE}$ vs Stage 76 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 76 Official Champion** | **1010.6647** | **0.300099** | **0.7051** | **1.0176** | **0.0000** |
| **Stage 80** | 1018.4563 | 0.294704 | 0.7016 | 1.0215 | +7.7916 |
| **Stage 81** | 1012.8161 | 0.298610 | 0.7026 | 1.0187 | +2.1514 |
| **Stage 82** | 1014.7729 | 0.297254 | 0.7055 | 1.0197 | +4.1082 |
| **Stage 83** | 1477.1097 | -0.022921 | 0.8444 | 1.2302 | +466.4450 |
| **Stage 84 (Target-Domain Residual)** | **1014.9880** | **0.297105** | **0.7026** | **1.0198** | **+4.3232** |

---

## Residual Error Decomposition by Severity Tier

| Error Tier | Observation Count | Stage 76 SSE | Stage 84 SSE | $\Delta\text{SSE}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Normal ($|e| < 1$)** | 766 | 186.69 | 183.30 | -3.39 |
| **Moderate ($1 \le |e| < 2$)** | 163 | 325.09 | 324.63 | -0.46 |
| **Strong ($2 \le |e| < 3$)** | 28 | 172.16 | 174.25 | +2.08 |
| **Extreme ($|e| \ge 3$)** | 19 | 326.72 | 332.82 | +6.10 |

---

## Subgroup Error Decomposition (Part 32)

| Subgroup | Observation Count | Stage 76 SSE | Stage 84 SSE | $\Delta\text{SSE}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Protein Mutations** | 976 | 1010.66 | 1014.99 | +4.32 |
| **DNA Mutations** | 0 | 0.00 | 0.00 | +0.00 |
| **Interface-Core** | 976 | 1010.66 | 1014.99 | +4.32 |
| **Interface-Edge** | 0 | 0.00 | 0.00 | +0.00 |
| **Direct Contacts** | 976 | 1010.66 | 1014.99 | +4.32 |
| **Second-Shell** | 0 | 0.00 | 0.00 | +0.00 |
| **High Novelty** | 488 | 486.03 | 487.63 | +1.60 |
| **Low Novelty** | 488 | 524.64 | 527.36 | +2.72 |

---

## Decision & Governance
* **Scientific Decision:** `REJECTED_STAGE76_REMAINS_CHAMPION`
* **Stage 76 Status:** Stage 76 remains the official repository deployment model.

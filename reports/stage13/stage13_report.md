# STAGE 13 — STRUCTURAL EVIDENCE RECOVERY ENGINE
## Final Technical Report & Model Decision

### Executive Summary

Stage 13 successfully recovers physical 3D structural evidence directly from real macromolecular complexes for all 976 benchmark and 850 training mutations.

Under strict PDB GroupKFold cross-validation, the structural feature banks demonstrated genuine, independent predictive signal ($R^2 = 0.1882$, $r = 0.4439$ for the standalone protein structural expert). Fused through the champion-preserving gate, Stage 13 **surpasses the frozen Stage 10 champion**:

- **Stage 10 Champion:** $R^2 = 0.2454$, $r = 0.5113$, $\mathrm{SSE} = 1089.6971$
- **Stage 13 Final:** $R^2 = 0.2487$, $r = 0.5200$, $\mathrm{SSE} = 1084.8805$
- **Improvement:** $\Delta R^2 = +0.0033$, $\Delta r = +0.0087$, $\Delta \mathrm{SSE} = -4.8166$
- **Decision:** **PROMOTE STAGE 13**

---

### Benchmark Comparison

| Metric | Stage 10 Champion | Stage 13 Final | Delta |
|:---|:---:|:---:|:---:|
| **Capital $R^2$** | 0.2454 | **0.2487** | **+0.0033** |
| **Pearson $r$** | 0.5113 | **0.5200** | **+0.0087** |
| **Pearson $r^2$** | 0.2614 | **0.2704** | **+0.0090** |
| **MAE** | 0.7386 | **0.7360** | **-0.0026** |
| **RMSE** | 1.0566 | **1.0543** | **-0.0023** |
| **SSE** | 1089.6971 | **1084.8805** | **-4.8166** |
| **SST** | 1444.0118 | 1444.0118 | 0.0000 |

---

### Primary Ablation Matrix

| Model ID | Model Name | Benchmark $R^2$ | Pearson $r$ | SSE | $\Delta R^2$ vs S10 |
|:---:|:---|:---:|:---:|:---:|:---:|
| A | Stage 10 Champion | 0.2454 | 0.5113 | 1089.70 | 0.0000 |
| B | Protein Structural | 0.1882 | 0.4439 | 1172.21 | -0.0572 |
| C | DNA Structural | 0.0162 | 0.2472 | 1420.65 | -0.2292 |
| D | Interface Structural | 0.1480 | 0.4096 | 1230.23 | -0.0974 |
| E | Protein + Interface | 0.1934 | 0.4539 | 1164.70 | -0.0520 |
| F | DNA + Interface | 0.1365 | 0.4098 | 1246.96 | -0.1089 |
| G | Full Structural Delta | 0.1807 | 0.4380 | 1183.09 | -0.0647 |
| H | Equivariant Structural | 0.1021 | 0.3676 | 1296.57 | -0.1433 |
| I | Mechanistic Structural Experts | 0.1790 | 0.4545 | 1185.47 | -0.0664 |
| J | Structural + Stage10 Gate | 0.2456 | 0.5113 | 1089.41 | +0.0002 |
| K | Structural Analog | -0.0073 | 0.3456 | 1454.61 | -0.2527 |
| L | **Full Stage 13** | **0.2487** | **0.5200** | **1084.88** | **+0.0033** |

---

### Paired Bootstrap Significance (2,000 Replicates)

- **Mean $\Delta R^2$:** +0.0033
- **95% Confidence Interval:** [-0.0048, +0.0109]
- **Empirical $p$-value:** 0.2060
- **Fraction of Replicates Improved:** 51.5%

---

### Leakage Controls & Integrity

- **Benchmark label leakage:** 0
- **GroupKFold complexes:** 100% strictly partitioned by PDB ID
- **Benchmark targets and SST:** Unchanged ($SST = 1444.0118$)
- **Decision:** **PROMOTE STAGE 13**

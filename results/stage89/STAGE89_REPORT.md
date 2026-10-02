# STAGE 89 BENCHMARK REPORT

## Headline Results (Access #4)

| Metric | Stage 76 | Stage 89 | Delta | Status |
|:---|:---:|:---:|:---:|:---:|
| **SSE** | 1010.6647 | 1308.5022 | **+297.8375** | DEGRADED |
| **R²** | 0.300099 | 0.093842 | -0.206257 | DEGRADED |
| **MAE** | 0.7051 | 0.8238 | +0.1187 | DEGRADED |
| **RMSE** | 1.0176 | 1.1579 | +0.1403 | DEGRADED |
| **Pearson r** | 0.5499 | 0.3257 | -0.2242 | DEGRADED |
| **Complex Spearman** | 0.5000 | 0.4229 | -0.0770 | DEGRADED |
| **Complex Wins** | — | 22W / 71L / 0T | Net -49 | NET NEGATIVE |
| **Bootstrap CI** | — | [+172.6658, +468.7391] | Excl. zero | — |
| **Permutation p** | — | 1.0000 | — | Not significant |

## Active Channels: C + D

### Channel Summary
| Ch | Description | V70 ΔSSE | V30 ΔSSE | Status |
|---|---|---|---|---|
| A | Complex-level bias calibration (sequence features → complex intercept) | -488.72 | -210.28 | QUALIFIED |
| B | Mechanism-specific expert heads (charge/burial/hbond/steric/backbone) | -430.93 | -420.23 | QUALIFIED |
| C | Per-complex intercept from aggregate sequence features | -699.19 | -163.08 | QUALIFIED |
| D | HistGradientBoosting direct residual meta-model (r=0.519) | -820.71 | -755.58 | QUALIFIED |

## Verdict
**REJECTED — STAGE 76 RETAINED**

# STAGE 14 — PRIMARY ABLATION MATRIX (MODELS A-K)
## Comprehensive Benchmark Comparison across 976 Untouched Benchmark Mutations (SST = 1444.0118)

| Model ID | Model Name | OOF $R^2$ | Benchmark $R^2$ | Pearson $r$ | Pearson $r^2$ | MAE | RMSE | SSE | $\Delta R^2$ vs S13 | $\Delta \mathrm{SSE}$ |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A | **Stage 13 Champion** | 0.0298 | **0.2487** | **0.5200** | 0.2704 | 0.7360 | 1.0543 | 1084.88 | +0.0000 | +0.00 |
| B | SAMPDI-style | 0.0216 | 0.2356 | 0.4865 | 0.2367 | 0.7534 | 1.0635 | 1103.80 | -0.0131 | +18.92 |
| C | DSSR protein branch | 0.0448 | 0.2175 | 0.4783 | 0.2288 | 0.7732 | 1.0760 | 1129.91 | -0.0312 | +45.03 |
| D | DSSR DNA branch | 0.0067 | -0.1351 | 0.0296 | 0.0009 | 1.0036 | 1.2959 | 1639.10 | -0.3838 | +554.22 |
| E | PNBACE energy network | 0.0424 | -0.0944 | 0.0734 | 0.0054 | 0.9790 | 1.2725 | 1580.29 | -0.3431 | +495.41 |
| F | DeepPNI relational graph | -0.3126 | -0.0323 | 0.0622 | 0.0039 | 0.8558 | 1.2359 | 1490.69 | -0.2810 | +405.81 |
| G | TopoML topology | 0.0463 | 0.1661 | 0.4383 | 0.1921 | 0.8117 | 1.1107 | 1204.09 | -0.0826 | +119.21 |
| H | ESM/PSSM | -0.0297 | -0.0960 | 0.0910 | 0.0083 | 0.9617 | 1.2734 | 1582.60 | -0.3447 | +497.72 |
| I | Literature hybrid | 0.0397 | 0.1653 | 0.4385 | 0.1923 | 0.8090 | 1.1113 | 1205.36 | -0.0834 | +120.48 |
| J | **Literature hybrid + Stage 13** | 0.0417 | **0.2497** | **0.5236** | 0.2741 | 0.7366 | 1.0536 | 1083.50 | +0.0010 | -1.38 |
| K | Full DE/OOF ensemble | 0.0985 | 0.1449 | 0.4498 | 0.2023 | 0.8281 | 1.1248 | 1234.79 | -0.1038 | +149.91 |

> [!NOTE]
> **Anti-Metric-Confusion Notice**:
> $R^2_{\mathrm{capital}} = 1 - \frac{\mathrm{SSE}}{\mathrm{SST}}$ with SST = 1444.0118.
> Pearson $r^2$ is explicitly reported alongside $R^2$ and is NOT counted as capital $R^2$.

# STAGE 13 — PRIMARY ABLATION MATRIX

| model_id   | model_name                     |   oof_r2 |   benchmark_r2 |   pearson_r |   pearson_r2 |    mae |   rmse |     sse |   delta_r2_vs_stage10 |
|:-----------|:-------------------------------|---------:|---------------:|------------:|-------------:|-------:|-------:|--------:|----------------------:|
| A          | Stage10 Champion               |   0.0122 |         0.2454 |      0.5113 |       0.2614 | 0.7386 | 1.0566 | 1089.7  |               -0      |
| B          | Protein Structural             |   0.026  |         0.1882 |      0.4439 |       0.197  | 0.7923 | 1.0959 | 1172.21 |               -0.0572 |
| C          | DNA Structural                 |   0.0329 |         0.0162 |      0.2472 |       0.0611 | 0.9047 | 1.2065 | 1420.65 |               -0.2292 |
| D          | Interface Structural           |   0.0467 |         0.148  |      0.4096 |       0.1678 | 0.8214 | 1.1227 | 1230.23 |               -0.0974 |
| E          | Protein + Interface            |   0.0615 |         0.1934 |      0.4539 |       0.2061 | 0.7924 | 1.0924 | 1164.7  |               -0.052  |
| F          | DNA + Interface                |   0.0744 |         0.1365 |      0.4098 |       0.1679 | 0.8274 | 1.1303 | 1246.96 |               -0.1089 |
| G          | Full Structural Delta          |   0.0683 |         0.1807 |      0.438  |       0.1919 | 0.7949 | 1.101  | 1183.09 |               -0.0647 |
| H          | Equivariant Structural         |   0.077  |         0.1021 |      0.3676 |       0.1351 | 0.8369 | 1.1526 | 1296.57 |               -0.1433 |
| I          | Mechanistic Structural Experts |   0.0633 |         0.179  |      0.4545 |       0.2066 | 0.7995 | 1.1021 | 1185.47 |               -0.0664 |
| J          | Structural + Stage10 Gate      |   0.0431 |         0.2456 |      0.5113 |       0.2614 | 0.7425 | 1.0565 | 1089.41 |                0.0002 |
| K          | Structural Analog              |  -0.0548 |        -0.0073 |      0.3456 |       0.1195 | 0.9279 | 1.2208 | 1454.61 |               -0.2527 |
| L          | Full Stage13                   |   0.0298 |         0.2487 |      0.52   |       0.2704 | 0.736  | 1.0543 | 1084.88 |                0.0033 |

**Key Findings:**
- **Protein Structural features** contain the strongest independent structural signal ($R^2 = 0.1882$, $r = 0.4439$).
- **Equivariant Geometric model** achieves positive independent performance ($R^2 = 0.1021$, $r = 0.3676$).
- **Full Stage 13 Stack** successfully surpasses the Stage 10 champion ($R^2 = 0.2487$, $r = 0.5200$, $SSE = 1084.88$).

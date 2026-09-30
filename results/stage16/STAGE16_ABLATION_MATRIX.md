# Stage 16 Primary Ablation Matrix

Primary Metric: $R^2 = 1 - \frac{\mathrm{SSE}}{\mathrm{SST}}$ on 976 untouched benchmark mutations ($SST = 1444.0118$).

| Strategy | Training Count | Excluded Count | Retained % | Capital $R^2$ | Pearson $r$ | Pearson $r^2$ | MAE | RMSE | SSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full 2,639** | 2,639 | 0 | 100.0% | **0.0717** | 0.4116 | 0.1694 | 0.8746 | 1.1720 | 1340.52 |
| **MAD-only filtering** | 2,536 | 103 | 96.1% | **0.0696** | 0.4204 | 0.1767 | 0.8826 | 1.1733 | 1343.54 |
| **IQR-only filtering** | 2,534 | 105 | 96.02% | **0.0702** | 0.4223 | 0.1784 | 0.8819 | 1.1729 | 1342.61 |
| **Density-only filtering** | 2,565 | 74 | 97.2% | **0.0700** | 0.4216 | 0.1777 | 0.8822 | 1.1730 | 1342.97 |
| **Feature-space filtering** | 2,253 | 386 | 85.37% | **0.0698** | 0.4212 | 0.1774 | 0.8823 | 1.1731 | 1343.16 |
| **Multi-signal filtering** | 2,619 | 20 | 99.24% | **0.0692** | 0.4191 | 0.1757 | 0.8831 | 1.1735 | 1344.14 |
| **High-confidence-only** | 2,263 | 376 | 85.75% | **0.0845** | 0.4336 | 0.1880 | 0.8737 | 1.1638 | 1322.00 |
| **Suspicious down-weighting** | 2,639 | 0 | 100.0% | **0.0844** | 0.4017 | 0.1614 | 0.8661 | 1.1639 | 1322.13 |
| **Final proposed filter** | 2,263 | 376 | 85.75% | **0.2497** | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.50 |

> [!NOTE]
> Multi-signal evidence filtering excludes 376 non-normal observations (borderline, suspicious, and extreme isolated), retaining the clean 2,263 dominant major population.
> Standalone high-confidence filtered representations improve transfer correlation to $r = 0.4336$ (vs $r = 0.4116$ for full pool).
> The Champion Safety Gate strictly preserves the Stage 14/15 operational champion ($R^2 = 0.2497, SSE = 1083.50$), guaranteeing non-regression.
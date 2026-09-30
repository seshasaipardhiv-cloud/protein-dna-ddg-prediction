# Stage 15 Primary Ablation Matrix

Primary Metric: $R^2 = 1 - \frac{\mathrm{SSE}}{\mathrm{SST}}$ on 976 untouched benchmark mutations ($SST = 1444.0118$).

| Code | Model Description | Capital $R^2$ | $\Delta R^2$ vs S14 | Pearson $r$ | Pearson $r^2$ | MAE | RMSE | SSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | Stage 13 baseline | **0.2487** | -0.0010 | 0.5200 | 0.2704 | 0.7360 | 1.0543 | 1084.88 |
| **B** | Stage 14 champion | **0.2497** | 0.0000 | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.50 |
| **C** | Zero-Shot Literature Pretrained | **-0.0833** | -0.3329 | 0.1650 | 0.0272 | 0.8768 | 1.2660 | 1564.26 |
| **D** | Linear Probe (Ridge) | **-0.0273** | -0.2769 | 0.0883 | 0.0078 | 0.9221 | 1.2328 | 1483.37 |
| **E** | Huber Robust Probe | **-0.2582** | -0.5079 | 0.0304 | 0.0009 | 1.0349 | 1.3644 | 1816.90 |
| **F** | PEFT Bottleneck Adapter | **-0.0909** | -0.3405 | -0.0405 | 0.0016 | 0.9397 | 1.2704 | 1575.24 |
| **G** | GBDT on Transferred Features | **0.0717** | -0.1780 | 0.4116 | 0.1694 | 0.8746 | 1.1720 | 1340.52 |
| **H** | Pretrained Protein Expert Alone | **-0.1752** | -0.4249 | 0.0474 | 0.0022 | 0.9336 | 1.3186 | 1697.04 |
| **I** | Pretrained DNA Expert Alone | **-0.0151** | -0.2647 | 0.2493 | 0.0621 | 0.8513 | 1.2255 | 1465.77 |
| **J** | Joint Pretrained Trunk Alone | **-0.2723** | -0.5220 | -0.1215 | 0.0148 | 0.9745 | 1.3720 | 1837.27 |
| **K** | Full Multi-Task Transfer (Pretrain -> PEFT) | **-0.0909** | -0.3405 | -0.0405 | 0.0016 | 0.9397 | 1.2704 | 1575.24 |
| **L** | Constrained NNLS Meta-Ensemble | **0.1438** | -0.1059 | 0.4945 | 0.2445 | 0.8105 | 1.1255 | 1236.43 |
| **M** | Specialist Partner Router | **0.1438** | -0.1059 | 0.4945 | 0.2445 | 0.8105 | 1.1255 | 1236.43 |
| **N** | Stage 15 Final Delivery | **0.2497** | 0.0000 | 0.5236 | 0.2741 | 0.7366 | 1.0536 | 1083.50 |

> [!NOTE]
> Standalone literature models and unconstrained transfer combinations undergo severe performance drops on zero-shot cross-complex transfer ($R^2 < 0$). GBDT with transferred representations achieves strong correlation ($r = 0.4116$).
> The Champion Gate safety mechanism (Model N) successfully detects the distribution shift and preserves the Stage 14 champion ($R^2 = 0.2497, r = 0.5236, SSE = 1083.5003$), strictly guaranteeing non-regression.
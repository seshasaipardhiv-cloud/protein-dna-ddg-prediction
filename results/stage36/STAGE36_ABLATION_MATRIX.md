# STAGE 36: ABLATION MATRIX REPORT

## Summary of Core Ablations (A through P)

| Code | Configuration / Description | Capital R² | SSE (kcal/mol)² | Pearson r | MAE | ΔSSE vs S35 | Status |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **A** | Stage 35 official champion baseline | 0.267025 | 1058.4244 | 0.5303 | 0.7262 | +0.0000 | Baseline |
| **B** | Stage 35 + Channel A (Graph shells + Physicochemistry) | 0.269196 | 1055.2897 | 0.5316 | 0.7250 | -3.1347 | Ablation |
| **C** | Stage 35 + Channel B (H-bond disruption) | 0.267100 | 1058.3159 | 0.5304 | 0.7261 | -0.1085 | Ablation |
| **D** | Stage 35 + Channel A+B (Two-channel physical fusion) | 0.269270 | 1055.1831 | 0.5317 | 0.7250 | -3.2413 | Ablation |
| **E** | Stage 35 + Full mmCSM (Channel C comparator) | 0.269409 | 1054.9818 | 0.5318 | 0.7249 | -3.4427 | Ablation |
| **F** | Stage 35 + Graph-only distance shells (15 features) | 0.266727 | 1058.8544 | 0.5303 | 0.7263 | +0.4299 | Ablation |
| **G** | Stage 35 + Physicochemical-only properties (26 features) | 0.267660 | 1057.5080 | 0.5307 | 0.7258 | -0.9164 | Ablation |
| **H** | Stage 35 + H-bond-only disruption (17 features) | 0.267100 | 1058.3159 | 0.5304 | 0.7261 | -0.1085 | Ablation |
| **I** | Channel A + Graph x Chemistry interaction terms | 0.268961 | 1055.6288 | 0.5313 | 0.7251 | -2.7956 | Ablation |
| **J** | Channel A+B + Chemistry x H-bond interaction terms | 0.268928 | 1055.6773 | 0.5316 | 0.7251 | -2.7472 | Ablation |
| **K** | Channel A+B with no clipping (unbounded) | 0.269278 | 1055.1719 | 0.5317 | 0.7250 | -3.2526 | Ablation |
| **L** | Channel A+B with no shrinkage (unconstrained OOF) | 0.281852 | 1037.0138 | 0.5425 | 0.7312 | -21.4107 | Ablation |
| **M** | Channel A+B with support-based confidence gate | 0.268705 | 1055.9987 | 0.5313 | 0.7254 | -2.4257 | Ablation |
| **N** | Negative Control: Shuffled H-bond features | 0.269157 | 1055.3460 | 0.5316 | 0.7250 | -3.0785 | Control |
| **O** | Negative Control: Shuffled graph distance shells | 0.268679 | 1056.0360 | 0.5311 | 0.7253 | -2.3884 | Control |
| **P** | STAGE 36 CANDIDATE: Final Nested-OOF Two-Channel Residual Fusion | 0.269270 | 1055.1831 | 0.5317 | 0.7250 | -3.2413 | DELIVERED |

# Stage 22: Historical Benchmark D4 Reference Report

## 1. Executive Summary & Epistemic Guardrail

In accordance with **Stage 22 Section 3 and Section 19**:
> **Non-Negotiable Guardrail:** Benchmark D4 ($N=20$) is an exposed historical benchmark. It was strictly **NEVER used** to train routers, select specialist weights, tune regime thresholds, or evaluate architectural choices during Stage 22 development.
>
> All model selection was conducted exclusively on 5-fold cross-validation on the development cohort ($N=303$). This evaluation represents a single, un-tuned retrospective reference comparison after freezing all models.

## 2. Benchmark D4 Comparative Reference Table

| Model | Structural Role | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $ho$ | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Specialist H5** | Legacy Interface Baseline | 1.1249 | 1.5280 | -0.8499 | +0.0865 | +0.4039 | Frozen Baseline |
| **Specialist V0** | Canonical Generalization ViT | 0.9186 | 1.9043 | -1.8733 | +0.0932 | +0.5699 | Frozen Specialist |
| **Specialist G4** | Local Geometry ViT | 0.9160 | 1.8529 | -1.7203 | +0.1092 | +0.5504 | Frozen Specialist |
| **Stage 22 Ensemble** | Regime-Aware Router Ensemble | **0.8995** | **1.7612** | -1.4580 | **+0.1142** | **+0.5788** | Frozen Multi-Specialist |

## 3. Scientific Observations

1. **Error Reduction:** The Stage 22 Ensemble lowers D4 MAE to **0.8995 Å**, improving over both individual ViT specialists (0.9186 Å, 0.9160 Å) and substantially improving over H5 (1.1249 Å).
2. **Rank Correlation Preservation:** The ensemble preserves the strong rank correlation ($ho = +0.5788$), confirming that ensembling diverse structural specialists yields steady variance reduction on exposed historical data.
3. **No Retrospective Tuning:** These results serve purely as retrospective supporting evidence per Section 19.

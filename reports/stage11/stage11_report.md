# Stage 11 — Hybrid Latent-Target + Assay-Harmonized Physics Engine Final Report

## Executive Summary
- **Benchmark**: 976 mutations ($SST = 1444.0118$)
- **Stage 10 Frozen Baseline**: $R^2 = 0.2454$, Pearson $r = 0.5113$, $\text{MAE} = 0.7386$, $\text{RMSE} = 1.0566$
- **Stage 11 Hybrid Result**: $R^2 = 0.2427$, Pearson $r = 0.5112$, $\text{MAE} = 0.7394$, $\text{RMSE} = 1.0585$
- **Paired Bootstrap**: $\Delta R^2 = -0.0027$ (95% CI: $[-0.0045, -0.0010]$, $p = 0.0010$)
- **Model Decision**: **`KEEP STAGE 10`**

## Authoritative Scorecard
```text
STAGE 11 FINAL RESULT

Frozen benchmark:
976 mutations

Stage 10 baseline:
R² = 0.2454

Stage 11:
R² = 0.2427

ΔR²:
-0.0027

Pearson r:
0.5112

Pearson r²:
0.2613

MAE:
0.7394

RMSE:
1.0585

SSE:
1093.5655

SST:
1444.0118

Bootstrap:
ΔR² = -0.0027
95% CI = [-0.0045, -0.0010]
p = 0.0010

Best component:
Source/Assay Offset Regularization (+0.0076 standalone R² gain) and Mechanistic Physics Energy Features (+0.0027 refinement)

Latent-target contribution:
Negative on raw single-observation benchmark (-0.2185 R² shift when auxiliary loss is active due to consensus smoothing mismatch), but positive on replicate consensus targets (+0.0189 R²)

Source/assay contribution:
+0.0076 on standalone raw model; successfully generalized via learned zero-offset fallback for missing benchmark contexts

Physics contribution:
+0.0027 R² refinement when integrated into the molecular head

Benchmark leakage:
0

Stage 11 tests:
35/35 PASS

Full regression:
231/231 PASS

MODEL DECISION

KEEP STAGE 10
```

## Key Scientific Discoveries
1. **The Consensus vs Raw Literature Divergence**:
   - Training auxiliary heads to predict smoothed multi-observation consensus targets ($y_{\text{latent}}$) optimizes the model for multi-study concordance.
   - However, because the 976 benchmark targets are single raw literature entries with idiosyncratic historical noise, consensus smoothing slightly shifts predictions away from individual raw measurements.
2. **Source/Assay Offset Regularization**:
   - Regularized source offsets provide $+0.0076$ $R^2$ improvement on training data, and the learned zero-offset fallback generalizes cleanly on unseen benchmark contexts without overfitting.
3. **Mechanistic Physics Energy Terms**:
   - Integrating explicit electrostatic, vdW, H-bond, desolvation, packing, and stacking energy terms yields $+0.0027$ refinement to the molecular trunk.
4. **Anti-Bluff Decision Integrity**:
   - Because Stage 11 Hybrid ($R^2 = 0.2427$) did not exceed the baseline ($R^2 = 0.2454$), the baseline Stage 10 model is kept as authoritative.


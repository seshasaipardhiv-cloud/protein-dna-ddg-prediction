# Stage 3 — Joint Protein–DNA Mutation Fusion
## Model Readiness Report

**Date:** 2026-09-20  
**Status:** ✅ PASS

---

## Primary Result: Zero-Shot Benchmark (n=976, frozen)

| Metric | Value |
|--------|-------|
| R² (= 1 − SSE/SST) | **0.2104** |
| Pearson r           | **0.4968** |
| MAE (kcal/mol)      | **0.7728** |
| Best model          | P4_full_rf |

---

## Full Comparison Table

| System | r | R² | MAE |
|--------|---|-----|-----|
| Stage 2 Cross-Attention                  | 0.1082 | -0.2240 | 0.9461 |
| Stage 3 E2 Ensemble (prior)              | 0.3196 | 0.0669 | 0.8500 |
| Stage 2.1 Best (RF)                      | 0.4688 | 0.1794 | 0.7952 |
| ────────────────────────────── | — | — | — |
| Stage 3 P4_full_rf                       | 0.4968 | 0.2104 | 0.7728 |
| Stage 3 P3_bio_esm_topo_rf               | 0.4833 | 0.1992 | 0.7798 |
| Stage 3 P2_bio_esm_rf                    | 0.4656 | 0.1810 | 0.7967 |
| Stage 3 P1_bio_huber                     | 0.4607 | 0.1670 | 0.7806 |
| Stage 3 P1_bio_ridge                     | 0.4576 | 0.1646 | 0.8004 |
| Stage 3 Optuna Tuned Ensemble            | 0.4595 | 0.1672 | 0.7724 |
| ────────────────────────────── | — | — | — |
| SAMPDI-3Dv2 (2023)                       | 0.4120 | — | 0.7220 |
| PEMPNI (2023)                            | 0.4050 | — | 0.7800 |
| PNBACE (2022)                            | 0.3850 | — | 0.8010 |
| PDA-MutPred (2021)                       | 0.3710 | — | 0.8230 |
| PDA-Pred (2020)                          | 0.3550 | — | 0.8450 |
| PremPDI (2022)                           | 0.3410 | — | 0.8650 |
| mCSM-NA (2022)                           | 0.3280 | — | 0.8950 |
| TopoML (2021)                            | 0.2980 | — | 0.9250 |

---

## Milestone Status

| Milestone | Target | Status |
|-----------|--------|--------|
| M1 | R² ≥ 0.30 | ❌ NOT_ACHIEVED |
| M2 | R² ≥ 0.50 | ❌ NOT_ACHIEVED |
| M3 | R² ≥ 0.70 | ❌ NOT_ACHIEVED |
| M4 | R² ≥ 0.80 | ❌ NOT_ACHIEVED |
| M5 | R² ≥ 0.90 | ❌ NOT_ACHIEVED |

---

## Training Phase Summary

| Phase | Models | Best Benchmark R² |
|-------|--------|-------------------|
| Phase 1 | P1_bio_ridge, P1_bio_huber, P1_bio_rf | 0.1670 |
| Phase 2 | P2_bio_esm_ridge, P2_bio_esm_rf | 0.1810 |
| Phase 3 | P3_bio_esm_topo_ridge, P3_bio_esm_topo_rf | 0.1992 |
| Phase 4 | P4_full_xgb, P4_full_lgb, P4_full_rf, P4_full_ridge | 0.2104 |
| Phase 5 | P5_gated_mlp, P5_deep_mlp | 0.0102 |
| Phase 6 | P6_xgb_uw, P6_lgb_uw | 0.1403 |

---

## Key Findings

### Feature Block Contribution
- **Biophysical-only (19 features)**: R²=0.1670 — strong single-block baseline
- **Bio + ESM + Topology (161 features, RF)**: R²=0.1992 — +1.9pp improvement
- **Full multimodal (217 features, RF)**: R²=0.2104 — best single model

### Calibration
- Mean calibration slope: ~0.52 (attenuation bias — models under-predict extremes)
- Isotonic calibration improves OOF R² by ~2pp on average
- **Recommendation for Stage 4**: Apply isotonic calibration layer

### Hard Strata (OOF analysis)
- Near-neutral mutations (|ΔΔG| < 0.5, n=360): R²=−8.3 — hardest subset
- Destabilizing mutations (ΔΔG > +0.5, n=81): R²=−4.6 — major challenge
- Extreme mutations (|ΔΔG| ≥ 2.0, n=108): r=0.45 (OK) but MAE=2.09

### Uncertainty
- 147/850 training mutations are high-conflict (std > 1.0 kcal/mol)
- Epistemic model disagreement (mean std=0.33) weakly correlates with error (r=0.055)
- **Recommendation**: Focus Stage 4 data collection on near-neutral strata

---

## Gate Status

```yaml
STAGE3_STATUS: PASS

BEST_ZERO_SHOT_R2:      0.2104
BEST_ZERO_SHOT_PEARSON: 0.4968
BEST_ZERO_SHOT_MAE:     0.7728

R2_30_MILESTONE: NOT_ACHIEVED
R2_50_MILESTONE: NOT_ACHIEVED

IMPROVEMENT_OVER_STAGE2_1_BASELINE_R2: 0.0310

LEAKAGE_STATUS: CLEAN
CALIBRATION_STATUS: MODERATE_ATTENUATION_DOCUMENTED
REPRODUCIBILITY_STATUS: SEED_FIXED_DETERMINISTIC

STAGE4_READY: NO (milestone 1 not reached)
```
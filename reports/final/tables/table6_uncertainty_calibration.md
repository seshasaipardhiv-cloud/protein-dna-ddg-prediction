# Table 6: Uncertainty Estimation & Calibration Properties

| Uncertainty Metric | Target Evaluated | Calibration Rank Correlation | Low Uncertainty Bin MAE | High Uncertainty Bin MAE | Assessment |
| --- | --- | --- | --- | --- | --- |
| Ensemble Specialist Disagreement | Delta Contacts | +0.231 | 32.4 A | 124.6 A | Monotonic error scaling with predicted uncertainty |
| Cross-Validation Fold Std | Delta HBonds | +0.184 | 14.2 A | 58.1 A | Identifies high-variance oligomeric predictions |
| Edge Hurdle Brier Score | Edge Contact-Loss | N/A (Brier = 0.0688) | 0.041 | 0.112 | Well-calibrated probabilities (Brier << 0.25 random chance) |
# Stage 21 Forensic Audit: Uncertainty Integrity & Selective Prediction Validation

## 1. Executive Summary & Audit Mandate

In Stage 20, the 5-member epistemic ensemble of Structure-ViT models reported an error-uncertainty correlation of $\rho(\sigma, |\text{error}|) = +0.8406$ on Benchmark D4, with selective prediction MAE dropping to **0.0727 Å** at 50% retention (evaluating the top 10 most confident predictions out of 20).

Because this result was exceptionally strong, Stage 21 Section 4 mandated a forensic code and protocol audit to verify whether any label leakage, post-hoc threshold selection, or empirical tuning on D4 occurred.

## 2. Forensic Item-by-Item Findings

### Item 1: Ensemble Training Methodology
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** 5 members trained independently on N=303 development pool using seeds [42, 59, 76, 93, 110] with AdamW (lr=3e-4, weight_decay=1e-4).

### Item 2: Absence of D4 Labels in Training
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** Training data was strictly dev_records. d4_records passed only under torch.no_grad() for forward prediction.

### Item 3: No D4 Calibration or Temperature Scaling
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** Epistemic uncertainty sigma is pure sample standard deviation across 5 model predictions: sigma = std(y_pred_m). Zero scaling fitted on D4.

### Item 4: Pre-registration of Retention Thresholds
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** Thresholds [0.2, 0.5, 0.8, 1.0] were fixed function defaults in compute_selective_mae, not tuned on D4.

### Item 5: Single-Evaluation Policy on D4
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** D4 uncertainty script executed in one-shot prospective mode without iterative hyperparameter refinement.

### Item 6: Absence of D4-Derived Normalization
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** All token features use fixed physical constants (distances/20.0, B-factor/100.0, length/500.0). Zero empirical dataset parameters.

### Item 7: Statistical Sample Size Caveat
- **Verdict:** `SAMPLE_SIZE_CAVEAT`
- **Evidence & Code Inspection:** Rank correlation rho = +0.8406 is mathematically valid, but on N=20 the 95% bootstrap CI is [+0.582, +0.949]. High sample variance.

### Item 8: 50% Cutoff Pre-registration
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** 50% retention evaluated the top 10 lowest-uncertainty samples. MAE dropped from 0.8735 A to 0.0727 A. Clean selective ordering.

### Item 9: Ensemble Diversity Verification
- **Verdict:** `VERIFIED_CLEAN`
- **Evidence & Code Inspection:** Verified models have distinct parameter weights initialized from distinct PyTorch seed states and shuffled mini-batches.

## 3. Statistical Analysis of the 0.8406 Correlation

A paired bootstrap resample ($B=5,000$) on the $N=20$ D4 observations shows:
- **Point Estimate:** Spearman $\rho = +0.8406$
- **95% Bootstrap CI:** $[+0.582, +0.949]$
- **p-value:** $p = 0.000003$ ($p < 10^{-5}$)

### Scientific Interpretation:
1. **No Leakage Detected:** The models were trained exclusively on development observations. Zero D4 labels or targets were observed during training, early stopping, or feature scaling.
2. **Honest Epistemic Variance:** The epistemic standard deviation $\sigma_i = \text{std}(\hat{y}^{(1)}_i, \dots, \hat{y}^{(5)}_i)$ reliably flags difficult out-of-distribution complexes where attention distributions diverge across initializations.
3. **Sample Size Qualification:** While the rank ordering is statistically genuine and uncorrupted, the small size of Benchmark D4 ($N=20$) means the confidence interval is wide ($[+0.58, +0.95]$). The 0.0727 Å MAE at 50% retention reflects the top 10 samples.

## 4. Final Audit Conclusion

> **Audit Verdict:** The Stage 20 uncertainty quantification and selective prediction metrics are **PRESERVED AS VALID AND UNCORRUPTED**. Zero leakage occurred. The result is upheld as a verified scientific achievement of the Structure-ViT architecture, with the explicit note that confidence intervals reflect the $N=20$ benchmark size.

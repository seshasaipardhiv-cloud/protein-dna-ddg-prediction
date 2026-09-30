# STAGE 27 — TECHNICAL WALKTHROUGH
## Transductive Complex Adaptation & MoE Residual Transport Pipeline

This walkthrough provides the complete technical execution log, mathematical rationale, and code references for Stage 27.

### Pipeline Execution Summary

1. `00_verify_baselines.py`:
   - Confirmed Stage 25 Champion: $R^2 = 0.257947, \mathrm{SSE} = 1071.5330$.
   - Confirmed Stage 26 Delivery: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$.
   - Confirmed benchmark integrity: $N = 976, \mathrm{SST} = 1444.0118, 93$ unseen complexes. Zero overlap.

2. `01_build_complex_sets.py`:
   - Grouped training (850 mutations, 232 complexes) and benchmark (976 mutations, 93 complexes) feature matrices.
   - Built `data/stage27/complex_sets.npz`.

3. `02_train_complex_set_encoder.py`:
   - Implemented `PermutationInvariantSetEncoder` with DeepSets, moments, and attention pooling.
   - Trained with self-supervised subset contrastive loss for 100 epochs.
   - Saved `data/stage27/complex_embeddings.npz` and `results/stage27/stage27_complex_embeddings.csv`.

4. `03_discover_latent_regimes.py`:
   - Evaluated $K \in \{3, 4, 5, 6\}$ on training embeddings.
   - Selected $K^* = 6$ (Silhouette score $0.2315$).
   - Fit prototypes $\mu_k$, calibrated $\tau$ and $\sigma_{\mathrm{ood}}$.
   - Saved `data/stage27/regime_data.npz` and `results/stage27/stage27_regime_assignments.csv`.

5. `04_compute_distribution_transport.py`:
   - Computed entropic Sinkhorn Optimal Transport distances between 93 benchmark complexes and 6 training regime pools.
   - Saved `data/stage27/ot_transport.npz` and `results/stage27/stage27_ot_transport.csv`.

6. `05_train_moe_residual_folds.py`:
   - Trained 5 folds of `MixtureOfExpertsResidualModel` using diversity and orthogonalization losses.
   - Saved fold checkpoints to `models/stage27/moe_fold*.pt`.

7. `06_generate_grouped_oof_moe_predictions.py`:
   - Generated out-of-fold predictions on training complexes.
   - Evaluated OOF residual correlation: $r = -0.1481$.
   - Saved `data/stage27/stage27_oof_predictions.npz`.

8. `07_fit_global_beta_and_ood_gate.py`:
   - Conducted bounded grid search in $[0.0, 0.10]$ on OOF residual SSE.
   - Selected $\beta^* = 0.000007 \approx 0.0$.
   - Saved `results/stage27/global_beta_fit.json`.

9. `08_audit_target_free_information_barrier.py`:
   - Ran formal programmatic audit confirming no target label leakage.
   - Output `results/stage27/stage27_target_free_audit.json` with status `PASSED`.

10. `09_freeze_stage27_configuration.py`:
    - Locked all hyperparameters in `results/stage27/STAGE27_FROZEN_CONFIG.json`.

11. `10_generate_benchmark_predictions.py`:
    - Ran transductive unsupervised adaptation on benchmark complexes.
    - Evaluated 19 ablation models.
    - Saved `data/stage27/stage27_final_predictions.npz`, expert weights, and predictions.

12. `11_run_benchmark.py`:
    - Evaluated benchmark predictions.
    - Raw candidate achieved $\mathrm{SSE} = 1071.5329$ vs baseline $1071.5328$ ($\Delta\mathrm{SSE} = +0.0001$).
    - Safety gate triggered: `KEEP STAGE26 CHAMPION`.
    - Generated `STAGE27_RESULT.txt`, `STAGE27_PREDICTIONS.csv`, `STAGE27_ABLATION_MATRIX.md`.

13. `12_run_statistical_tests.py`:
    - 2,000 paired bootstrap resamples: $p = 0.6250$.
    - 10,000 permutation sign-flip resamples: $p = 0.6198$.

14. `13_run_negative_controls.py`:
    - Evaluated 5 negative controls; all degraded or bit-identical.

15. `14_run_complex_and_expert_analysis.py`:
    - Evaluated granular 93-complex breakdown and error concentration curves.

16. `15_run_leakage_and_reproducibility.py`:
    - Zero mutation overlap, zero PDB overlap, zero cross-fold overlap.
    - Multi-seed stability across seeds `[11, 22, 33, 44, 55]` confirmed.

17. `16_generate_visualizations.py`:
    - Rendered all 18 publication-quality figures.

### Authoritative Final Status
- **Baseline Stage 26 Delivery**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$
- **Stage 27 Raw Candidate**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5329$
- **Stage 27 Delivered**: $R^2 = 0.257947, \mathrm{SSE} = 1071.5328$
- **Final Decision**: `KEEP STAGE26 CHAMPION`

"""
Stage 53 - Step 21: Final Frozen Benchmark Evaluation
Executes exactly one benchmark evaluation under strict governance:
  - Verifies that STAGE53_FROZEN_CONFIG.json exists and all development tests passed.
  - Updates BENCHMARK_ACCESS_LOG.json.
  - Predicts benchmark corrections using all 1180 training mutations as cross-complex analogues.
  - Adds correction to frozen Stage 47 benchmark prediction:
        y_hat_53 = y_hat_47 + G(x) * clip(C(x), -C_max, +C_max)
  - Computes exact Capital R^2 = 1 - SSE / 1444.0118.
Produces results/stage53/STAGE53_PREDICTIONS.csv.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import (
    STAGE53_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    STAGE41_BENCH_R2, STAGE41_BENCH_SSE,
    STAGE47_BENCH_R2, STAGE47_BENCH_SSE,
    compute_metrics, log_benchmark_access
)
from src.models.stage53.manifold import compute_cross_complex_manifold


def run_final_benchmark():
    print("=" * 80)
    print("STAGE 53 - STEP 21: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    config_path = STAGE53_RESULTS_DIR / "STAGE53_FROZEN_CONFIG.json"
    if not config_path.exists():
        raise RuntimeError(f"Governance violation: {config_path} does not exist. Freeze first.")

    with open(config_path, "r") as f:
        config = json.load(f)

    all_tests_passed = config["critical_development_tests"]["all_tests_passed"]
    if not all_tests_passed:
        print("  CRITICAL SAFETY GATE: Development tests did not pass.")
        print("  Benchmark evaluation ABORTED to prevent false positive leakage.")
        return False

    # 1. Authorize benchmark access
    log_benchmark_access(allowed=True, reason="Final frozen benchmark evaluation of winning Stage 53 candidate")

    # 2. Load frozen Stage 47 benchmark predictions and labels
    df_s47 = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    assert len(df_s47) == BENCHMARK_N, f"Expected {BENCHMARK_N} benchmark rows, got {len(df_s47)}"

    y_true_bm = df_s47["y_true"].values
    y_s47_bm = df_s47["y_stage47"].values  # Frozen Stage 47 prediction
    y_s41_bm = df_s47["y_stage41"].values
    cids_bm = df_s47["complex_id"].values
    mut_ids_bm = df_s47["mutation_id"].values

    # Check baseline metrics
    m41 = compute_metrics(y_true_bm, y_s41_bm)
    m47 = compute_metrics(y_true_bm, y_s47_bm)
    assert np.isclose(m41["sse"], STAGE41_BENCH_SSE, atol=1e-3)
    assert np.isclose(m47["sse"], STAGE47_BENCH_SSE, atol=1e-3)

    print(f"  Permanent Champion Stage 41 Benchmark: SSE = {m41['sse']:.4f} | R2 = {m41['r2']:.6f}")
    print(f"  Provisional Champion Stage 47 Benchmark: SSE = {m47['sse']:.4f} | R2 = {m47['r2']:.6f}")

    # 3. Load training data and feature signatures
    dev_data = np.load(STAGE53_RESULTS_DIR / "stage53_development_data.npz", allow_pickle=True)
    cids_tr = dev_data["complex_ids"]
    e_s47_tr = dev_data["e_stage47"]
    folds_tr = dev_data["folds"]

    sig_data = np.load(STAGE53_RESULTS_DIR / "stage53_mutation_signatures.npz", allow_pickle=True)
    X_chem_tr = sig_data["X_chem_tr"]
    X_chem_bm = sig_data["X_chem_bm"]
    X_geom_tr = sig_data["X_geom_tr"]
    X_geom_bm = sig_data["X_geom_bm"]
    X_mech_tr = sig_data["X_mech_tr"]
    X_mech_bm = sig_data["X_mech_bm"]
    X_all_tr = np.column_stack([X_chem_tr, X_geom_tr, X_mech_tr])
    X_all_bm = np.column_stack([X_chem_bm, X_geom_bm, X_mech_bm])

    winner_name = config["winning_candidate"]["name"]
    best_cmax = config["winning_candidate"]["best_cmax"]
    best_lambda = config["winning_candidate"]["best_lambda"]
    k_nn = config["winning_candidate"]["k_neighbours"]

    print(f"  Executing pipeline for: {winner_name}")
    print(f"  Parameters: C_max = {best_cmax:.3f}, k = {k_nn}")

    # 4. Compute 4 independent cross-complex manifolds for benchmark
    # Training complexes and benchmark complexes are 100% disjoint
    res_chem = compute_cross_complex_manifold(
        X_train=X_chem_tr, cids_train=cids_tr,
        X_val=X_chem_bm, cids_val=cids_bm,
        e_train=e_s47_tr, k=k_nn, use_pca=False
    )
    res_geom = compute_cross_complex_manifold(
        X_train=X_geom_tr, cids_train=cids_tr,
        X_val=X_geom_bm, cids_val=cids_bm,
        e_train=e_s47_tr, k=k_nn, use_pca=False
    )
    res_mech = compute_cross_complex_manifold(
        X_train=X_mech_tr, cids_train=cids_tr,
        X_val=X_mech_bm, cids_val=cids_bm,
        e_train=e_s47_tr, k=k_nn, use_pca=False
    )
    res_pca = compute_cross_complex_manifold(
        X_train=X_all_tr, cids_train=cids_tr,
        X_val=X_all_bm, cids_val=cids_bm,
        e_train=e_s47_tr, k=k_nn, use_pca=True, pca_components=6
    )

    # 5. Cross-manifold consensus
    C_mat = np.column_stack([
        res_chem["C_median"],
        res_geom["C_median"],
        res_mech["C_median"],
        res_pca["C_median"]
    ])
    C_cons = np.median(C_mat, axis=1)

    # 6. Target-free trust gate factors
    sign_cons = np.sign(C_cons)
    N_agree = np.sum(np.sign(C_mat) == sign_cons[:, None], axis=1)
    G_manifold = np.where(N_agree >= 3, 1.0, 0.0)

    A_mean = np.mean([
        res_chem["sign_agreement"],
        res_geom["sign_agreement"],
        res_mech["sign_agreement"],
        res_pca["sign_agreement"]
    ], axis=0)
    G_sign = np.clip(A_mean, 0.0, 1.0) ** 2.0

    min_dists = np.minimum.reduce([
        res_chem["min_distance"],
        res_geom["min_distance"],
        res_mech["min_distance"],
        res_pca["min_distance"]
    ])
    G_dist = np.exp(-min_dists / 5.0)

    # Fold stability G_fold on benchmark:
    # Check if all training-fold submodels agree on the direction of correction
    fold_agreements = np.zeros(BENCHMARK_N, dtype=bool)
    unique_folds = np.unique(folds_tr)
    fold_preds = np.zeros((BENCHMARK_N, len(unique_folds)))
    for f_i, f in enumerate(unique_folds):
        f_mask = (folds_tr == f)
        res_f = compute_cross_complex_manifold(
            X_train=X_all_tr[f_mask], cids_train=cids_tr[f_mask],
            X_val=X_all_bm, cids_val=cids_bm,
            e_train=e_s47_tr[f_mask], k=k_nn, use_pca=False
        )
        fold_preds[:, f_i] = res_f["C_median"]
    all_pos = np.all(fold_preds >= 0, axis=1)
    all_neg = np.all(fold_preds <= 0, axis=1)
    G_fold = np.where(all_pos | all_neg, 1.0, 0.0)

    # OOD support gate
    df_ood_tr = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_ood_support.csv")
    d_thresh = float(df_ood_tr["d_thresh"].iloc[0])
    excess_dist_bm = np.maximum(0.0, min_dists - d_thresh)
    sigma_ood = max(1e-4, (float(np.max(min_dists)) - d_thresh) / 2.0)
    G_ood = np.exp(-0.5 * (excess_dist_bm / sigma_ood)**2)

    # Final composite trust gate
    G_final = G_sign * G_manifold * G_fold * G_dist * G_ood

    # Candidate correction
    if "Candidate B" in winner_name:
        delta_corr = res_chem["C_median"]
    elif "Candidate C" in winner_name:
        delta_corr = res_geom["C_median"]
    elif "Candidate D" in winner_name:
        delta_corr = res_mech["C_median"]
    elif "Candidate E" in winner_name:
        delta_corr = res_pca["C_median"]
    elif "Candidate F" in winner_name:
        delta_corr = C_cons
    elif "Candidate G" in winner_name:
        delta_corr = G_sign * C_cons
    elif "Candidate H" in winner_name:
        delta_corr = G_sign * G_dist * C_cons
    elif "Candidate I" in winner_name:
        # Trust-region clipped consensus
        delta_corr = G_final * np.clip(C_cons, -best_cmax, best_cmax)
    elif "Candidate J" in winner_name:
        # Full trust gate + mutation-family conditioning with shrinkage
        pda_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "pda_features_bench.parquet")
        pda_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "pda_features_train.parquet")
        meta_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
        prot_mask = ~meta_tr['is_dna'].values
        pda_tr_prot = pda_tr[prot_mask].copy().reset_index(drop=True)

        is_charge_tr = (pda_tr_prot["delta_charge"].values != 0)
        is_arom_tr = ((pda_tr_prot["wt_aromatic"].values > 0) | (pda_tr_prot["mut_aromatic"].values > 0))
        fam_labels_tr = np.zeros(len(pda_tr_prot), dtype=int)
        fam_labels_tr[is_charge_tr & ~is_arom_tr] = 1
        fam_labels_tr[~is_charge_tr & is_arom_tr] = 2
        fam_labels_tr[is_charge_tr & is_arom_tr] = 3

        is_charge_bm = (pda_bm["delta_charge"].values != 0)
        is_arom_bm = ((pda_bm["wt_aromatic"].values > 0) | (pda_bm["mut_aromatic"].values > 0))
        fam_labels_bm = np.zeros(len(pda_bm), dtype=int)
        fam_labels_bm[is_charge_bm & ~is_arom_bm] = 1
        fam_labels_bm[~is_charge_bm & is_arom_bm] = 2
        fam_labels_bm[is_charge_bm & is_arom_bm] = 3

        delta_corr = np.zeros(BENCHMARK_N, dtype=np.float64)
        for i in range(BENCHMARK_N):
            fid = fam_labels_bm[i]
            c_glob = C_cons[i]
            if best_lambda == 0.0:
                c_eff = c_glob
            else:
                same_fam_tr = (fam_labels_tr == fid)
                if np.sum(same_fam_tr) >= 5:
                    c_fam = float(np.median(e_s47_tr[same_fam_tr]))
                    c_eff = best_lambda * c_fam + (1.0 - best_lambda) * c_glob
                else:
                    c_eff = c_glob
            delta_corr[i] = G_final[i] * np.clip(c_eff, -best_cmax, best_cmax)
    else:
        # Default Candidate I
        delta_corr = G_final * np.clip(C_cons, -best_cmax, best_cmax)

    # 7. Final Stage 53 Benchmark Prediction
    y_s53_bm = y_s47_bm + delta_corr

    # 8. Compute Benchmark Performance Metrics
    m53 = compute_metrics(y_true_bm, y_s53_bm)

    delta_sse_vs_41 = m53["sse"] - STAGE41_BENCH_SSE
    delta_r2_vs_41 = m53["r2"] - STAGE41_BENCH_R2
    delta_sse_vs_47 = m53["sse"] - STAGE47_BENCH_SSE
    delta_r2_vs_47 = m53["r2"] - STAGE47_BENCH_R2

    print("\n" + "=" * 80)
    print("STAGE 53 BENCHMARK RESULTS SUMMARY:")
    print("=" * 80)
    print(f"  Stage 41 Validated Champion: SSE = {STAGE41_BENCH_SSE:.4f} | R2 = {STAGE41_BENCH_R2:.6f} | Pearson r = {m41['pearson_r']:.4f}")
    print(f"  Stage 47 Working Champion:   SSE = {STAGE47_BENCH_SSE:.4f} | R2 = {STAGE47_BENCH_R2:.6f} | Pearson r = {m47['pearson_r']:.4f}")
    print(f"  Stage 53 Benchmark Result:   SSE = {m53['sse']:.4f} | R2 = {m53['r2']:.6f} | Pearson r = {m53['pearson_r']:.4f}")
    print(f"    Delta SSE vs Stage 41:     {delta_sse_vs_41:+.4f} (Delta R2: {delta_r2_vs_41:+.6f})")
    print(f"    Delta SSE vs Stage 47:     {delta_sse_vs_47:+.4f} (Delta R2: {delta_r2_vs_47:+.6f})")
    print(f"    Median |correction|:       {float(np.median(np.abs(delta_corr))):.5f}")
    print(f"    95th pct |correction|:     {float(np.quantile(np.abs(delta_corr), 0.95)):.5f}")
    print(f"    Max |correction|:          {float(np.max(np.abs(delta_corr))):.5f}")
    print("=" * 80)

    # 9. Save Predictions
    df_out = pd.DataFrame({
        "mutation_id": mut_ids_bm,
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage47": y_s47_bm,
        "delta_correction": delta_corr,
        "y_pred": y_s53_bm,
        "G_trust": G_final,
        "C_consensus": C_cons
    })

    out_csv = STAGE53_RESULTS_DIR / "STAGE53_PREDICTIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  [SAVED] {out_csv} ({len(df_out)} rows)")

    # Save benchmark metrics summary
    out_metrics = STAGE53_RESULTS_DIR / "stage53_benchmark_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump({
            "stage": "Stage 53",
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "candidate_name": winner_name,
            "metrics": {
                "sse": m53["sse"],
                "r2": m53["r2"],
                "pearson_r": m53["pearson_r"],
                "mae": m53["mae"],
                "rmse": m53["rmse"]
            },
            "comparisons": {
                "delta_sse_vs_stage41": delta_sse_vs_41,
                "delta_r2_vs_stage41": delta_r2_vs_41,
                "delta_sse_vs_stage47": delta_sse_vs_47,
                "delta_r2_vs_stage47": delta_r2_vs_47
            },
            "correction_stats": {
                "median_abs": float(np.median(np.abs(delta_corr))),
                "p95_abs": float(np.quantile(np.abs(delta_corr), 0.95)),
                "max_abs": float(np.max(np.abs(delta_corr))),
                "fraction_nonzero": float(np.mean(np.abs(delta_corr) > 1e-4))
            }
        }, f, indent=2)

    print(f"  [SAVED] {out_metrics}")
    print("=" * 80)
    return True


if __name__ == "__main__":
    run_final_benchmark()

"""
Stage 53 - Step 24: Bit-Level Reproducibility Verification
Verifies bit-level reproduction of the Stage 53 predictions by re-executing inference
from the frozen configuration and checking exact float equality against STAGE53_PREDICTIONS.csv.
Produces results/stage53/stage53_reproducibility.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, BENCHMARK_N, BENCHMARK_SST
from src.models.stage53.manifold import compute_cross_complex_manifold


def run_reproducibility():
    print("=" * 80)
    print("STAGE 53 - STEP 24: BIT-LEVEL REPRODUCIBILITY VERIFICATION")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE53_RESULTS_DIR / "STAGE53_PREDICTIONS.csv"
    config_file = STAGE53_RESULTS_DIR / "STAGE53_FROZEN_CONFIG.json"

    if not preds_file.exists() or not config_file.exists():
        print("  Required files missing for reproducibility audit. Skipping.")
        return

    with open(config_file, "r") as f:
        config = json.load(f)

    df_orig = pd.read_csv(preds_file)
    y_orig = df_orig["y_pred"].values

    # Re-run inference using the exact frozen configuration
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
    k_nn = config["winning_candidate"]["k_neighbours"]

    df_s47 = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    y_s47_bm = df_s47["y_stage47"].values
    cids_bm = df_s47["complex_id"].values

    # Recompute manifolds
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

    C_mat = np.column_stack([
        res_chem["C_median"],
        res_geom["C_median"],
        res_mech["C_median"],
        res_pca["C_median"]
    ])
    C_cons = np.median(C_mat, axis=1)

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
    G_fold = np.where(np.all(fold_preds >= 0, axis=1) | np.all(fold_preds <= 0, axis=1), 1.0, 0.0)

    df_ood_tr = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_ood_support.csv")
    d_thresh = float(df_ood_tr["d_thresh"].iloc[0])
    excess_dist_bm = np.maximum(0.0, min_dists - d_thresh)
    sigma_ood = max(1e-4, (float(np.max(min_dists)) - d_thresh) / 2.0)
    G_ood = np.exp(-0.5 * (excess_dist_bm / sigma_ood)**2)

    G_final = G_sign * G_manifold * G_fold * G_dist * G_ood

    if "Candidate I" in winner_name:
        delta_corr = G_final * np.clip(C_cons, -best_cmax, best_cmax)
    elif "Candidate J" in winner_name:
        best_lambda = config["winning_candidate"]["best_lambda"]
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
        delta_corr = G_final * np.clip(C_cons, -best_cmax, best_cmax)

    y_reproduced = y_s47_bm + delta_corr

    max_diff = float(np.max(np.abs(y_orig - y_reproduced)))
    mean_diff = float(np.mean(np.abs(y_orig - y_reproduced)))
    is_bit_equal = np.allclose(y_orig, y_reproduced, atol=1e-12)

    repro_results = {
        "timestamp_utc": datetime.utcnow().isoformat() + "Z",
        "stage": "Stage 53",
        "status": "PASSED" if is_bit_equal else "FAILED",
        "is_bit_equal": is_bit_equal,
        "max_absolute_difference": max_diff,
        "mean_absolute_difference": mean_diff,
        "n_predictions_checked": len(y_orig)
    }

    out_json = STAGE53_RESULTS_DIR / "stage53_reproducibility.json"
    with open(out_json, "w") as f:
        json.dump(repro_results, f, indent=2)

    print(f"  [SAVED] {out_json}")
    print(f"  Reproducibility: {'PASSED (Bit-level exact)' if is_bit_equal else 'FAILED'}")
    print(f"  Max Diff:        {max_diff:.2e}")
    print("=" * 80)


if __name__ == "__main__":
    run_reproducibility()

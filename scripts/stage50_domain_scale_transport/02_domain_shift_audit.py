"""
Stage 50 - Step 02: Target-Free Domain Shift Characterization
Implements Section 2 & 4:
  - Audits distribution shift between Development Pool (N = 1180) and Benchmark Pool (N = 976)
  - Evaluates 90 target-free features across:
      * Contact variables (CN, NO, OO, NP, total_contacts, contact_density, delta_interface, etc.)
      * Mutation composition (delta_hydropathy, delta_volume, delta_charge, delta_aromatic, etc.)
      * Structural & burial variables (rsa_complex, delta_asa, rin_degree, secondary structure)
      * Hydrogen bonding & clash proxies
  - Computes:
      * Standardized Mean Difference (Cohen's d)
      * Wasserstein Distance (Earth Mover's Distance)
      * Kolmogorov-Smirnov (KS) statistic and p-value
      * Training-vs-Benchmark percentile shift
  - Outputs:
      * results/stage50/stage50_domain_shift.csv
      * results/stage50/stage50_domain_features.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wasserstein_distance, ks_2samp

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N

def run_domain_shift_audit():
    print("=" * 80)
    print("STAGE 50 - STEP 02: TARGET-FREE DOMAIN SHIFT AUDIT")
    print("=" * 80)

    # 1. Load Data
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")

    assert len(df_tr) == TRAINING_PROTEIN_N, f"Row count mismatch in train: {len(df_tr)} != {TRAINING_PROTEIN_N}"
    assert len(df_bm) == BENCHMARK_N, f"Row count mismatch in bench: {len(df_bm)} != {BENCHMARK_N}"

    feature_cols = list(df_tr.columns)
    print(f"Loaded {len(feature_cols)} features for {len(df_tr)} training and {len(df_bm)} benchmark mutations.")

    records = []
    for col in feature_cols:
        x_tr = df_tr[col].values.astype(np.float64)
        x_bm = df_bm[col].values.astype(np.float64)

        mean_tr = float(np.mean(x_tr))
        mean_bm = float(np.mean(x_bm))
        std_tr = float(np.std(x_tr))
        std_bm = float(np.std(x_bm))
        med_tr = float(np.median(x_tr))
        med_bm = float(np.median(x_bm))

        # Pooled std and Cohen's d
        pooled_std = np.sqrt(0.5 * (std_tr ** 2 + std_bm ** 2))
        cohen_d = float((mean_bm - mean_tr) / (pooled_std + 1e-8))

        # Wasserstein Distance
        w_dist = float(wasserstein_distance(x_tr, x_bm))

        # Kolmogorov-Smirnov Test
        ks_res = ks_2samp(x_tr, x_bm)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)

        # Percentile Shift (where does benchmark median land in training distribution?)
        pct_shift = float(np.mean(x_tr <= med_bm) * 100.0)

        # Category tagging
        if "contact" in col.lower() or col.startswith("contacts_") or "dna_distance" in col:
            category = "Contact"
        elif "hb_" in col or "donor" in col or "acceptor" in col:
            category = "Hydrogen_Bonding"
        elif "delta_" in col or "wt_" in col or "mut_" in col or "blosum" in col or "alanine" in col:
            category = "Mutation_Composition"
        elif "energy" in col or "clash" in col or "potential" in col:
            category = "Physics_Energy"
        elif "rsa" in col or "sasa" in col or "buried" in col or "interface" in col:
            category = "Solvent_Interface"
        elif "ss_" in col or "rin_" in col or "hub" in col:
            category = "Secondary_Network"
        else:
            category = "Other"

        records.append({
            "feature": col,
            "category": category,
            "mean_train": mean_tr,
            "mean_bench": mean_bm,
            "std_train": std_tr,
            "std_bench": std_bm,
            "median_train": med_tr,
            "median_bench": med_bm,
            "cohen_d": cohen_d,
            "abs_cohen_d": abs(cohen_d),
            "wasserstein_distance": w_dist,
            "ks_statistic": ks_stat,
            "ks_pvalue": ks_pval,
            "benchmark_median_train_percentile": pct_shift
        })

    df_shift = pd.DataFrame(records).sort_values("abs_cohen_d", ascending=False)
    out_csv = STAGE50_RESULTS_DIR / "stage50_domain_shift.csv"
    df_shift.to_csv(out_csv, index=False)

    print(f"\n[OK] Domain Shift Audit saved to: {out_csv}")
    print("\nTop 15 Features by Standardized Domain Shift (|Cohen's d|):")
    print(df_shift[["feature", "category", "mean_train", "mean_bench", "cohen_d", "ks_statistic", "benchmark_median_train_percentile"]].head(15).to_string(index=False))

    # Also load contact targets and identifiers for saving comprehensive npz
    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    cids_tr = data48["cids_tr"]
    cids_bm = data48["cids_bm"]
    y_true_tr = data48["y_true_tr"]
    y_s41_tr = data48["y_s41_tr"]
    e41_tr = data48["e41_tr"]
    y_true_bm = data48["y_true_bm"]
    y_s41_bm = data48["y_s41_bm"]
    folds_tr = data48["folds_tr"]
    X_tr_A = data48["X_tr_A"]
    X_bm_A = data48["X_bm_A"]

    X_tr_full = df_tr.values.astype(np.float64)
    X_bm_full = df_bm.values.astype(np.float64)

    out_npz = STAGE50_RESULTS_DIR / "stage50_domain_features.npz"
    np.savez_compressed(
        out_npz,
        X_tr_full=X_tr_full,
        X_bm_full=X_bm_full,
        feature_names=feature_cols,
        cids_tr=cids_tr,
        cids_bm=cids_bm,
        y_true_tr=y_true_tr,
        y_s41_tr=y_s41_tr,
        e41_tr=e41_tr,
        y_true_bm=y_true_bm,
        y_s41_bm=y_s41_bm,
        folds_tr=folds_tr,
        X_tr_A=X_tr_A,
        X_bm_A=X_bm_A
    )
    print(f"[OK] Full Domain Features NPZ saved to: {out_npz}")
    print("=" * 80)

if __name__ == "__main__":
    run_domain_shift_audit()

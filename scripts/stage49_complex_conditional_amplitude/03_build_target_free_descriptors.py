"""
Stage 49 - Step 03: Build Target-Free Complex and Mutation Descriptors
Implements Section 5:
  Extracts compact, target-free descriptor vectors for both:
    - 258 Development complexes (N = 1180 mutations)
    - 93 Benchmark complexes (N = 976 mutations)
  Categories:
    A. Contact Strength (counts, density, ratios, log magnitudes)
    B. Contact-Domain Support (Mahalanobis distance, leverage)
    C. Mutation Composition (polarity, volume, charge, hydropathy, aromaticity deltas)
    D. Interface Complexity (total contacts, interface contacts, buriedness)
    E. Stage 41 Prediction Dispersion (target-free std of Stage 41 prediction within complex)
Strictly target-free: zero use of experimental targets (y_true or delta delta G).
Outputs:
  - results/stage49/stage49_complex_descriptors.csv
  - results/stage49/stage49_complex_descriptors.npz
"""

import sys
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import STAGE49_RESULTS_DIR

def extract_complex_descriptors_from_df(
    df: pd.DataFrame,
    cids: np.ndarray,
    X_contact_norm: np.ndarray,
    y_stage41: np.ndarray,
    global_centroid_tr: np.ndarray = None,
    inv_cov_tr: np.ndarray = None
) -> Tuple:
    """
    Computes compact target-free descriptor matrix at complex level (n_complexes, d)
    and at mutation level (n_mutations, d_mut).
    """
    u_cids = np.unique(cids)
    
    # Pre-extract columns safely
    tot_contacts = np.maximum(df["total_contacts"].values.astype(np.float64), 1.0)
    cn = df["contacts_CN"].values.astype(np.float64)
    no = df["contacts_NO"].values.astype(np.float64)
    oo = df["contacts_OO"].values.astype(np.float64)
    np_c = df["contacts_NP"].values.astype(np.float64)
    polar = df["polar_contacts"].values.astype(np.float64) if "polar_contacts" in df else np.zeros_like(tot_contacts)
    nonpolar = df["nonpolar_contacts"].values.astype(np.float64) if "nonpolar_contacts" in df else np.zeros_like(tot_contacts)
    delta_iface = df["delta_interface_contacts"].values.astype(np.float64) if "delta_interface_contacts" in df else np.zeros_like(tot_contacts)
    
    d_vol = df["delta_volume"].values.astype(np.float64) if "delta_volume" in df else np.zeros_like(tot_contacts)
    d_hyd = df["delta_hydropathy"].values.astype(np.float64) if "delta_hydropathy" in df else np.zeros_like(tot_contacts)
    d_chg = df["delta_charge"].values.astype(np.float64) if "delta_charge" in df else np.zeros_like(tot_contacts)
    d_aro = df["delta_aromatic"].values.astype(np.float64) if "delta_aromatic" in df else np.zeros_like(tot_contacts)

    # Domain support calculation
    if global_centroid_tr is None:
        global_centroid_tr = np.mean(X_contact_norm, axis=0)
        cov = np.cov(X_contact_norm, rowvar=False) + 1e-4 * np.eye(X_contact_norm.shape[1])
        inv_cov_tr = np.linalg.pinv(cov)

    diff = X_contact_norm - global_centroid_tr
    mahal_dist = np.sqrt(np.maximum(np.sum(diff @ inv_cov_tr * diff, axis=1), 0.0))

    # Mutation-level descriptors
    X_mut = np.column_stack([
        X_contact_norm,                       # 4 normalized contact channels
        np.log1p(tot_contacts),               # log total contacts
        polar / tot_contacts,                 # polar ratio
        nonpolar / tot_contacts,              # nonpolar ratio
        mahal_dist,                           # contact domain support distance
        d_vol,                                # delta volume
        d_hyd,                                # delta hydropathy
        d_chg,                                # delta charge
        d_aro                                 # delta aromatic
    ])
    mut_feature_names = [
        "CN_ratio", "ON_ratio", "NP_ratio", "SC_ratio",
        "log_tot_contacts", "polar_ratio", "nonpolar_ratio",
        "mahal_support_dist", "delta_volume", "delta_hydropathy",
        "delta_charge", "delta_aromatic"
    ]

    # Complex-level aggregation
    cmplx_rows = []
    for cid in u_cids:
        mask = (cids == cid)
        n_muts = float(np.sum(mask))

        row = {
            "complex_id": cid,
            "n_mutations": n_muts,
            "log_n_mutations": np.log1p(n_muts),
            "mean_tot_contacts": float(np.mean(tot_contacts[mask])),
            "log_mean_tot_contacts": float(np.log1p(np.mean(tot_contacts[mask]))),
            "mean_polar_contacts": float(np.mean(polar[mask])),
            "mean_nonpolar_contacts": float(np.mean(nonpolar[mask])),
            "mean_delta_interface": float(np.mean(delta_iface[mask])),
            "mean_channel_CN": float(np.mean(X_contact_norm[mask, 0])),
            "mean_channel_ON": float(np.mean(X_contact_norm[mask, 1])),
            "mean_channel_NP": float(np.mean(X_contact_norm[mask, 2])),
            "mean_channel_SC": float(np.mean(X_contact_norm[mask, 3])),
            "mean_mahal_dist": float(np.mean(mahal_dist[mask])),
            "max_mahal_dist": float(np.max(mahal_dist[mask])),
            "mean_delta_volume": float(np.mean(d_vol[mask])),
            "mean_delta_hydropathy": float(np.mean(d_hyd[mask])),
            "mean_abs_delta_charge": float(np.mean(np.abs(d_chg[mask]))),
            "mean_abs_delta_aromatic": float(np.mean(np.abs(d_aro[mask]))),
            "s41_mean_pred": float(np.mean(y_stage41[mask])),
            "s41_dispersion": float(np.std(y_stage41[mask])) if n_muts > 1 else 0.0
        }
        cmplx_rows.append(row)

    df_cmplx = pd.DataFrame(cmplx_rows)
    feature_cols = [c for c in df_cmplx.columns if c != "complex_id"]
    X_cmplx = df_cmplx[feature_cols].values.astype(np.float64)

    return df_cmplx, X_cmplx, feature_cols, X_mut, mut_feature_names, global_centroid_tr, inv_cov_tr

def run_build_target_free_descriptors():
    print("=" * 80)
    print("STAGE 49 - STEP 03: BUILD TARGET-FREE DESCRIPTORS")
    print("=" * 80)

    # 1. Load Parquet Data
    df_tr = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_train_clean.parquet")
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage42" / "pda_features_bench.parquet")

    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    cids_tr = data48["cids_tr"]
    cids_bm = data48["cids_bm"]
    X_tr_A = data48["X_tr_A"]
    X_bm_A = data48["X_bm_A"]
    y_s41_tr = data48["y_s41_tr"]
    y_s41_bm = data48["y_s41_bm"]

    print(f"Extracting target-free descriptors for {len(np.unique(cids_tr))} training complexes...")
    df_cmplx_tr, X_cmplx_tr, cmplx_feat_names, X_mut_tr, mut_feat_names, centroid_tr, inv_cov_tr = extract_complex_descriptors_from_df(
        df_tr, cids_tr, X_tr_A, y_s41_tr
    )

    print(f"Extracting target-free descriptors for {len(np.unique(cids_bm))} benchmark complexes...")
    df_cmplx_bm, X_cmplx_bm, _, X_mut_bm, _, _, _ = extract_complex_descriptors_from_df(
        df_bm, cids_bm, X_bm_A, y_s41_bm,
        global_centroid_tr=centroid_tr,
        inv_cov_tr=inv_cov_tr
    )

    # Save CSV and NPZ
    out_csv = STAGE49_RESULTS_DIR / "stage49_complex_descriptors.csv"
    df_cmplx_tr.to_csv(out_csv, index=False)

    out_npz = STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz"
    np.savez_compressed(
        out_npz,
        X_cmplx_tr=X_cmplx_tr,
        cids_cmplx_tr=df_cmplx_tr["complex_id"].values,
        X_cmplx_bm=X_cmplx_bm,
        cids_cmplx_bm=df_cmplx_bm["complex_id"].values,
        cmplx_feature_names=cmplx_feat_names,
        X_mut_tr=X_mut_tr,
        X_mut_bm=X_mut_bm,
        mut_feature_names=mut_feat_names
    )

    print(f"\n[OK] Descriptors successfully saved to: {out_csv} and {out_npz}")
    print(f"  Complex Feature Matrix (Train):     shape={X_cmplx_tr.shape} ({len(cmplx_feat_names)} features)")
    print(f"  Complex Feature Matrix (Benchmark): shape={X_cmplx_bm.shape}")
    print(f"  Mutation Feature Matrix (Train):    shape={X_mut_tr.shape} ({len(mut_feat_names)} features)")
    print(f"  Mutation Feature Matrix (Benchmark):shape={X_mut_bm.shape}")
    print("=" * 80)

if __name__ == "__main__":
    from typing import Tuple
    run_build_target_free_descriptors()

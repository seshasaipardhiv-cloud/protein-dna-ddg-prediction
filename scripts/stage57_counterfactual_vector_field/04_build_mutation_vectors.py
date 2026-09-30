"""
Stage 57 — Step 04: Build Transformation Vectors (Direction and Magnitude).
For each mutation:
  v_i = z_MUT - z_WT
Normalizes strictly inside training folds.
Decomposes transformation into:
  - Magnitude: ||v_i||
  - Direction: v_hat_i = v_i / (||v_i|| + eps)
Explicitly separates direction from magnitude across Chemistry, Structural, and Combined spaces.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
coords_data = np.load(OUT / "stage57_transformation_coordinates.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage57_oof_aligned.csv")

folds_tr = df_oof["fold"].values
N_tr     = len(folds_tr)
EPS      = 1e-7

Z_all_tr    = coords_data["Z_all_tr"]
Z_chem_tr   = coords_data["Z_chem_tr"]
Z_struct_tr = coords_data["Z_struct_tr"]

Z_all_bm    = coords_data["Z_all_bm"]
Z_chem_bm   = coords_data["Z_chem_bm"]
Z_struct_bm = coords_data["Z_struct_bm"]

def compute_dir_mag_oof(Z_raw, folds):
    """
    Computes standardized vectors, magnitudes, and unit directions strictly OOF.
    Scalers are fit ONLY on folds != k.
    """
    N, D = Z_raw.shape
    V_scaled = np.zeros_like(Z_raw)
    mag      = np.zeros(N, dtype=np.float32)
    V_hat    = np.zeros_like(Z_raw)
    
    for f in np.unique(folds):
        tr_mask = folds != f
        va_mask = folds == f
        
        mu  = Z_raw[tr_mask].mean(axis=0)
        std = Z_raw[tr_mask].std(axis=0)
        std[std < 1e-6] = 1.0
        
        # Scale validation fold using training parameters
        v_va = (Z_raw[va_mask] - mu) / std
        m_va = np.linalg.norm(v_va, axis=1).astype(np.float32)
        v_h_va = (v_va / (m_va[:, None] + EPS)).astype(np.float32)
        
        V_scaled[va_mask] = v_va
        mag[va_mask]      = m_va
        V_hat[va_mask]    = v_h_va
        
    return V_scaled, mag, V_hat

print("Computing strictly OOF transformation vectors for development...")
V_all_oof, mag_all_oof, V_all_hat_oof       = compute_dir_mag_oof(Z_all_tr, folds_tr)
V_chem_oof, mag_chem_oof, V_chem_hat_oof    = compute_dir_mag_oof(Z_chem_tr, folds_tr)
V_struct_oof, mag_struct_oof, V_struct_hat_oof = compute_dir_mag_oof(Z_struct_tr, folds_tr)

# Full training fit (for benchmark use after freeze)
mu_all = Z_all_tr.mean(axis=0)
std_all = Z_all_tr.std(axis=0)
std_all[std_all < 1e-6] = 1.0

V_all_tr_full = (Z_all_tr - mu_all) / std_all
mag_all_tr_full = np.linalg.norm(V_all_tr_full, axis=1).astype(np.float32)
V_all_tr_hat_full = (V_all_tr_full / (mag_all_tr_full[:, None] + EPS)).astype(np.float32)

V_all_bm_full = (Z_all_bm - mu_all) / std_all
mag_all_bm_full = np.linalg.norm(V_all_bm_full, axis=1).astype(np.float32)
V_all_bm_hat_full = (V_all_bm_full / (mag_all_bm_full[:, None] + EPS)).astype(np.float32)

# Chemistry full fit
mu_chem = Z_chem_tr.mean(axis=0)
std_chem = Z_chem_tr.std(axis=0)
std_chem[std_chem < 1e-6] = 1.0
V_chem_tr_full = (Z_chem_tr - mu_chem) / std_chem
mag_chem_tr_full = np.linalg.norm(V_chem_tr_full, axis=1).astype(np.float32)
V_chem_tr_hat_full = (V_chem_tr_full / (mag_chem_tr_full[:, None] + EPS)).astype(np.float32)

V_chem_bm_full = (Z_chem_bm - mu_chem) / std_chem
mag_chem_bm_full = np.linalg.norm(V_chem_bm_full, axis=1).astype(np.float32)
V_chem_bm_hat_full = (V_chem_bm_full / (mag_chem_bm_full[:, None] + EPS)).astype(np.float32)

# Structural full fit
mu_struct = Z_struct_tr.mean(axis=0)
std_struct = Z_struct_tr.std(axis=0)
std_struct[std_struct < 1e-6] = 1.0
V_struct_tr_full = (Z_struct_tr - mu_struct) / std_struct
mag_struct_tr_full = np.linalg.norm(V_struct_tr_full, axis=1).astype(np.float32)
V_struct_tr_hat_full = (V_struct_tr_full / (mag_struct_tr_full[:, None] + EPS)).astype(np.float32)

V_struct_bm_full = (Z_struct_bm - mu_struct) / std_struct
mag_struct_bm_full = np.linalg.norm(V_struct_bm_full, axis=1).astype(np.float32)
V_struct_bm_hat_full = (V_struct_bm_full / (mag_struct_bm_full[:, None] + EPS)).astype(np.float32)

print("Transformation Vector Summaries (OOF):")
print(f"  All vector magnitude mean   : {mag_all_oof.mean():.4f} ± {mag_all_oof.std():.4f}")
print(f"  Chem vector magnitude mean  : {mag_chem_oof.mean():.4f} ± {mag_chem_oof.std():.4f}")
print(f"  Struct vector magnitude mean: {mag_struct_oof.mean():.4f} ± {mag_struct_oof.std():.4f}")

out_npz = OUT / "stage57_mutation_vectors.npz"
np.savez_compressed(
    out_npz,
    # OOF development vectors
    V_all_oof=V_all_oof,
    mag_all_oof=mag_all_oof,
    V_all_hat_oof=V_all_hat_oof,
    V_chem_oof=V_chem_oof,
    mag_chem_oof=mag_chem_oof,
    V_chem_hat_oof=V_chem_hat_oof,
    V_struct_oof=V_struct_oof,
    mag_struct_oof=mag_struct_oof,
    V_struct_hat_oof=V_struct_hat_oof,
    # Full train & benchmark vectors
    V_all_tr_full=V_all_tr_full,
    mag_all_tr_full=mag_all_tr_full,
    V_all_tr_hat_full=V_all_tr_hat_full,
    V_all_bm_full=V_all_bm_full,
    mag_all_bm_full=mag_all_bm_full,
    V_all_bm_hat_full=V_all_bm_hat_full,
    V_chem_tr_full=V_chem_tr_full,
    mag_chem_tr_full=mag_chem_tr_full,
    V_chem_tr_hat_full=V_chem_tr_hat_full,
    V_chem_bm_full=V_chem_bm_full,
    mag_chem_bm_full=mag_chem_bm_full,
    V_chem_bm_hat_full=V_chem_bm_hat_full,
    V_struct_tr_full=V_struct_tr_full,
    mag_struct_tr_full=mag_struct_tr_full,
    V_struct_tr_hat_full=V_struct_tr_hat_full,
    V_struct_bm_full=V_struct_bm_full,
    mag_struct_bm_full=mag_struct_bm_full,
    V_struct_bm_hat_full=V_struct_bm_hat_full
)
print(f"Written transformation vectors → {out_npz}")

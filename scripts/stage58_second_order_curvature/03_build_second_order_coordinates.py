"""
Stage 58 — Step 03: Build Second-Order Transformation Coordinates.
Constructs continuous transformation coordinates matching Stage 57 (17 dimensions):
  - 9 Biochemical coordinates: [Δcharge, Δvolume, Δhydropathy, Δpolarity, Δaromaticity,
                                Δdonors, Δacceptors, ΔpI, ΔMW]
  - 8 Structural coordinates:  [Δpacking, Δcontact density, ΔH-bond, Δpolar contacts,
                                Δnonpolar contacts, Δelectrostatic, ΔvdW, ΔSASA]
Normalizes strictly within training folds.
Constructs quadratic expansion basis (squared features v_d^2 and cross-products).
Outputs stage58_second_order_coordinates.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
coords_57 = np.load("results/stage57/stage57_transformation_coordinates.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

folds_tr = df_oof["fold"].values.astype(int)
N_tr     = len(folds_tr)
EPS      = 1e-7

Z_all_tr = coords_57["Z_all_tr"].astype(np.float32)
Z_all_bm = coords_57["Z_all_bm"].astype(np.float32)
chem_cols = coords_57["chem_coords"].tolist()
struct_cols = coords_57["struct_coords"].tolist()
all_cols = coords_57["all_coords"].tolist()

D = Z_all_tr.shape[1]
assert D == 17, f"Expected 17 transformation dimensions, got {D}"

# ── 1. Strictly OOF Standardized Vectors v ────────────────────────────────────
V_oof = np.zeros_like(Z_all_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_tr  = Z_all_tr[tr].mean(axis=0)
    std_tr = Z_all_tr[tr].std(axis=0)
    std_tr[std_tr < 1e-6] = 1.0
    
    V_oof[va] = (Z_all_tr[va] - mu_tr) / std_tr

# ── 2. Full Train Scaled Vectors for Benchmark Application ────────────────────
mu_full  = Z_all_tr.mean(axis=0)
std_full = Z_all_tr.std(axis=0)
std_full[std_full < 1e-6] = 1.0

V_tr_full = (Z_all_tr - mu_full) / std_full
V_bm_full = (Z_all_bm - mu_full) / std_full

# ── 3. Diagonal Quadratic Coordinate Features (v_d^2) ─────────────────────────
V_sq_oof     = V_oof**2
V_sq_tr_full = V_tr_full**2
V_sq_bm_full = V_bm_full**2

print("Second-Order Transformation Coordinates Built:")
print(f"  Coordinates Dimension (D)   : {D} (9 chem + 8 struct)")
print(f"  Development Samples         : {N_tr}")
print(f"  Benchmark Samples           : {len(Z_all_bm)}")
print(f"  V_sq_oof Mean               : {V_sq_oof.mean():.4f} ± {V_sq_oof.std():.4f}")

out_npz = OUT / "stage58_second_order_coordinates.npz"
np.savez_compressed(
    out_npz,
    V_oof=V_oof,
    V_sq_oof=V_sq_oof,
    V_tr_full=V_tr_full,
    V_sq_tr_full=V_sq_tr_full,
    V_bm_full=V_bm_full,
    V_sq_bm_full=V_sq_bm_full,
    all_coords=all_cols,
    chem_coords=chem_cols,
    struct_coords=struct_cols
)
print(f"Written Second-Order Coordinates → {out_npz}")

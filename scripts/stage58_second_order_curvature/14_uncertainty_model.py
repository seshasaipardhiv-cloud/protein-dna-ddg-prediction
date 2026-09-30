"""
Stage 58 — Step 14: Second-Order Curvature Uncertainty Model.
Constructs composite curvature uncertainty sigma_H from:
  1. Multi-model second-order dispersion (C_H MAD)
  2. Tensor asymmetry (S_H)
  3. First-order path curvature (C_path)
  4. Local vector-field curl (curl_total)
Computes stability gate G_stability = exp(-0.5 * sigma_H / med_sigma).
Outputs stage58_uncertainty.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
cons_data = np.load(OUT / "stage58_curvature_consensus.npz", allow_pickle=True)
sym_data  = np.load(OUT / "stage58_hessian_symmetry.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

C_H        = cons_data["C_H_mad"].astype(np.float32)
S_H        = sym_data["S_H_empirical"].astype(np.float32)
C_path     = df_oof["C_path"].values.astype(np.float32)
curl_total = df_oof["curl_total"].values.astype(np.float32)
folds_tr   = df_oof["fold"].values.astype(int)
N          = len(df_oof)
EPS        = 1e-7

# Standardize components on training folds to compute composite uncertainty
sigma_H = np.zeros(N, dtype=np.float32)
G_stability = np.zeros(N, dtype=np.float32)

print("Building Second-Order Curvature Uncertainty Model...")

for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    med_CH   = np.median(C_H[tr]) + EPS
    med_SH   = np.median(S_H[tr]) + EPS
    med_Cp   = np.median(C_path[tr]) + EPS
    med_curl = np.median(curl_total[tr]) + EPS
    
    # Normalized uncertainty combination
    u_va = (
        0.40 * (C_H[va] / med_CH) +
        0.25 * (S_H[va] / med_SH) +
        0.20 * (C_path[va] / med_Cp) +
        0.15 * (curl_total[va] / med_curl)
    )
    sigma_H[va] = u_va
    
    # Stability discount gate
    med_u = np.median(sigma_H[tr]) if f > 0 else 1.0
    G_stability[va] = np.exp(-0.5 * u_va / (med_u + EPS))

print("\nSecond-Order Uncertainty Summary:")
print(f"  sigma_H Mean ± Std     : {sigma_H.mean():.4f} ± {sigma_H.std():.4f} (median: {np.median(sigma_H):.4f})")
print(f"  G_stability Mean ± Std : {G_stability.mean():.4f} ± {G_stability.std():.4f}")

df_unc = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "C_H_mad": C_H,
    "S_H": S_H,
    "sigma_H": sigma_H,
    "G_stability": G_stability
})

csv_path = OUT / "stage58_uncertainty.csv"
df_unc.to_csv(csv_path, index=False)
print(f"Written Uncertainty CSV → {csv_path}")

npz_path = OUT / "stage58_uncertainty.npz"
np.savez_compressed(
    npz_path,
    sigma_H=sigma_H,
    G_stability=G_stability
)
print(f"Written Uncertainty NPZ → {npz_path}")

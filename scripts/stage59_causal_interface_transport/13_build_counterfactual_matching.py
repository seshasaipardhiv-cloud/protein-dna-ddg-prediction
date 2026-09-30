"""
Stage 59 — Step 13: Cross-Complex Counterfactual State Matching.
For each mutation i, identifies cross-complex counterfactual analogues that share:
  1. Similar WT interface microenvironments (B_j ≈ B_i)
  2. Similar mutation-induced interaction transformations (ΔM_j ≈ ΔM_i)
  3. Different PDB complex (PDB_j != PDB_i) in training folds.
Estimates the counterfactual transported residual shift:
  tau_CF = \sum_j w_ij * (e_j - m(B_j)) / \sum_j w_ij
Outputs stage59_counterfactual_matches.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist

OUT = Path("results/stage59")
wt_data   = np.load(OUT / "stage59_wt_mutation_states.npz", allow_pickle=True)
dm_data   = np.load(OUT / "stage59_interaction_transformations.npz", allow_pickle=True)
nuis_data = np.load(OUT / "stage59_outcome_nuisance_model.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")

B_oof   = wt_data["B_oof"]
dM_oof  = dm_data["dM_oof"]
m_B_oof = nuis_data["m_B_oof"].astype(np.float32)
e_57    = df_oof["e_57"].values.astype(np.float32)
cids    = np.array(df_oof["complex_id"].values, dtype=str)
folds   = np.array(df_oof["fold"].values, dtype=int)
N       = len(df_oof)
K_CF    = 10
EPS     = 1e-7

tau_CF         = np.zeros(N, dtype=np.float32)
mean_cf_dists  = np.zeros(N, dtype=np.float32)
cf_indices_all = np.zeros((N, K_CF), dtype=int)

print(f"Finding cross-complex counterfactual matches for {N} mutations...")

for f in np.unique(folds):
    tr_indices = np.where(folds != f)[0]
    va_indices = np.where(folds == f)[0]
    
    # Distance in background B space and transformation ΔM space
    D_B  = cdist(B_oof[va_indices], B_oof[tr_indices], metric='euclidean').astype(np.float32)
    D_dM = cdist(dM_oof[va_indices], dM_oof[tr_indices], metric='euclidean').astype(np.float32)
    
    # Normalize by median distance
    D_B  /= (np.median(D_B) + EPS)
    D_dM /= (np.median(D_dM) + EPS)
    
    D_joint = 0.5 * D_B + 0.5 * D_dM
    
    # Mask out same PDB complex
    cids_va = cids[va_indices]
    cids_tr = cids[tr_indices]
    same_cid = (cids_va[:, None] == cids_tr[None, :])
    D_joint[same_cid] = 1e6
    
    top_matches = np.argsort(D_joint, axis=1)[:, :K_CF]
    sigma_cf = np.median(D_joint[D_joint < 1e5]) + EPS
    
    for i_local, va_idx in enumerate(va_indices):
        m_local = top_matches[i_local]
        m_global = tr_indices[m_local]
        dists = D_joint[i_local, m_local]
        
        weights = np.exp(-0.5 * (dists / sigma_cf)**2)
        weights /= (weights.sum() + EPS)
        
        # Outcome-adjusted residual shift of counterfactual analogue
        r_adj_nbrs = e_57[m_global] - m_B_oof[m_global]
        tau_cf_val = float(np.sum(weights * r_adj_nbrs))
        
        tau_CF[va_idx] = tau_cf_val
        mean_cf_dists[va_idx] = float(np.mean(dists))
        cf_indices_all[va_idx] = m_global

corr_cf_e = np.corrcoef(tau_CF, e_57)[0, 1]
print("\nCounterfactual Matching Diagnostics:")
print(f"  tau_CF Mean ± Std    : {tau_CF.mean():.4f} ± {tau_CF.std():.4f}")
print(f"  Corr(tau_CF, e_57)   : {corr_cf_e:.4f}")
print(f"  Mean CF Joint Dist   : {mean_cf_dists.mean():.4f} ± {mean_cf_dists.std():.4f}")

df_summary = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "tau_CF": tau_CF,
    "mean_cf_dist": mean_cf_dists
})
csv_path = OUT / "stage59_counterfactual_matches.csv"
df_summary.to_csv(csv_path, index=False)
print(f"Written Counterfactual Matches CSV → {csv_path}")

npz_path = OUT / "stage59_counterfactual_matches.npz"
np.savez_compressed(
    npz_path,
    tau_CF=tau_CF,
    mean_cf_dists=mean_cf_dists,
    cf_indices_all=cf_indices_all,
    corr_cf_e=corr_cf_e
)
print(f"Written Counterfactual Matches NPZ → {npz_path}")

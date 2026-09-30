"""
Stage 59 — Step 09: Difference-in-Differences Mutation Effect Estimator.
For each mutation i with matched cross-complex controls j (B_j ≈ B_i):
  D_{ij} = (e_i - e_j) - [m(B_i) - m(B_j)]
Computes the difference-in-differences contrast:
  tau_DiD = e_i - [m(B_i) + \sum_j w_ij (e_j - m(B_j)) / \sum_j w_ij]
Isolates the mutation-induced interaction effect after subtracting matched interface background nuisance.
Outputs stage59_difference_in_differences.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
match_data = np.load(OUT / "stage59_matched_controls.npz", allow_pickle=True)
nuis_data  = np.load(OUT / "stage59_outcome_nuisance_model.npz", allow_pickle=True)
df_oof     = pd.read_csv(OUT / "stage59_oof_residuals.csv")

m_B_oof    = nuis_data["m_B_oof"].astype(np.float32)
e_57       = df_oof["e_57"].values.astype(np.float32)
matched_idx = match_data["matched_indices"]
matched_dst = match_data["matched_distances"]
N          = len(df_oof)
EPS        = 1e-7

tau_DiD          = np.zeros(N, dtype=np.float32)
matched_baseline = np.zeros(N, dtype=np.float32)

print("Computing Difference-in-Differences mutation contrasts across matched controls...")

sigma_dist = np.median(matched_dst) + EPS

for i in range(N):
    nbrs = matched_idx[i]
    dists = matched_dst[i]
    
    weights = np.exp(-0.5 * (dists / sigma_dist)**2)
    weights /= (weights.sum() + EPS)
    
    # Matched control residual nuisance: (e_j - m(B_j))
    control_nuisance = e_57[nbrs] - m_B_oof[nbrs]
    w_control_nuisance = np.sum(weights * control_nuisance)
    
    # Baseline expected residual for this microenvironment
    b_est = m_B_oof[i] + w_control_nuisance
    matched_baseline[i] = b_est
    
    # Difference-in-differences contrast
    tau_DiD[i] = e_57[i] - b_est

corr_did_e = np.corrcoef(tau_DiD, e_57)[0, 1]
print("\nDifference-in-Differences Diagnostics:")
print(f"  Matched Baseline Mean ± Std : {matched_baseline.mean():.4f} ± {matched_baseline.std():.4f}")
print(f"  tau_DiD Mean ± Std          : {tau_DiD.mean():.4f} ± {tau_DiD.std():.4f}")
print(f"  Corr(tau_DiD, e_57)         : {corr_did_e:.4f}")
print(f"  Variance Reduction vs e_57  : {(1.0 - np.var(tau_DiD)/np.var(e_57))*100:.2f}%")

out_npz = OUT / "stage59_difference_in_differences.npz"
np.savez_compressed(
    out_npz,
    tau_DiD=tau_DiD,
    matched_baseline=matched_baseline,
    corr_did_e=corr_did_e
)
print(f"Written Difference-in-Differences NPZ → {out_npz}")

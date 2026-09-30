"""
Stage 57 — Step 15: Decision-Theoretic Safety Gate & Action Grid.
Constructs conservative target-free vector-field gate:
  G_VF = G_support * G_direction * G_curvature * G_curl * G_OOD
Evaluates counterfactual action grid:
  alpha in {-1.0, -0.5, -0.25, +0.25, +0.5, +0.75, +1.0}
  c = alpha * c_path
Applies conservative utility criterion:
  U(c) = 2*c*e - c^2
  U_safe = E[U(c)|x] - kappa * sigma_U > 0
Selects (alpha, Cmax, kappa) strictly through nested development CV.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
curv_data = np.load(OUT / "stage57_curvature.npz", allow_pickle=True)
curl_data = np.load(OUT / "stage57_curl.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage57_field_consensus.npz", allow_pickle=True)
nbr_data  = np.load(OUT / "stage57_cross_complex_neighbours.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")

c_path         = path_data["c_path"].astype(np.float32)
G_curvature    = curv_data["G_curvature"].astype(np.float32)
A_path         = curv_data["A_path"].astype(np.float32)
G_curl         = curl_data["G_curl"].astype(np.float32)
sigma_disagree = cons_data["sigma_disagree"].astype(np.float32)
nbr_dists      = nbr_data["oof_neighbour_dists"].astype(np.float32)

folds_tr = np.array(df_oof["fold"].values, dtype=int)
e_56_oof = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr     = len(df_oof)
EPS      = 1e-7

# 1. G_support: based on average neighbour distance
mean_nbr_dists = np.nanmean(nbr_dists, axis=1)
G_support = np.zeros(N_tr, dtype=np.float32)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    med_dist = np.median(mean_nbr_dists[tr]) + EPS
    G_support[va] = np.exp(-0.5 * mean_nbr_dists[va] / med_dist)

# 2. G_direction: binary requirement A_path >= 0.8
G_direction = (A_path >= 0.8).astype(np.float32)

# 3. G_OOD: based on max neighbour distance
G_OOD = np.clip(1.0 - mean_nbr_dists / (np.percentile(mean_nbr_dists, 95) + EPS), 0.0, 1.0).astype(np.float32)

# 4. Composite Target-Free Vector-Field Gate G_VF
G_VF = (G_support * G_direction * G_curvature * G_curl * G_OOD).astype(np.float32)

print("Conservative Vector-Field Gate Diagnostics:")
print(f"  G_support   mean : {G_support.mean():.4f}")
print(f"  G_direction mean : {G_direction.mean():.4f}")
print(f"  G_curvature mean : {G_curvature.mean():.4f}")
print(f"  G_curl      mean : {G_curl.mean():.4f}")
print(f"  G_OOD       mean : {G_OOD.mean():.4f}")
print(f"  Composite G_VF   : {G_VF.mean():.4f} (fraction > 0.1: {(G_VF > 0.1).mean()*100:.1f}%)")

# 5. Grid Search for optimal action parameters via nested CV
ALPHA_GRID = [-1.0, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0]
CMAX_GRID  = [0.005, 0.010, 0.015, 0.020, 0.030]
KAPPA_GRID = [0.5, 1.0, 1.5]

best_params_per_fold = {}
oof_c_gated = np.zeros(N_tr, dtype=np.float32)
oof_gate_active = np.zeros(N_tr, dtype=bool)

for f in np.unique(folds_tr):
    tr_indices = np.where(folds_tr != f)[0]
    va_indices = np.where(folds_tr == f)[0]
    
    sub_folds = folds_tr[tr_indices]
    sub_unique = np.unique(sub_folds)
    
    best_loss = 1e9
    best_p = (0.5, 0.01, 1.0)
    
    for alpha in ALPHA_GRID:
        for cmax in CMAX_GRID:
            for kappa in KAPPA_GRID:
                losses = []
                for sf in sub_unique:
                    s_tr = tr_indices[sub_folds != sf]
                    s_va = tr_indices[sub_folds == sf]
                    
                    c_prop = alpha * G_VF[s_va] * np.clip(c_path[s_va], -cmax, cmax)
                    # Utility gate
                    U = 2 * c_prop * e_56_oof[s_va] - c_prop**2
                    sig_U = np.abs(c_prop) * sigma_disagree[s_va] + np.abs(c_prop)*0.5 + EPS
                    gate = (U - kappa * sig_U) > 0
                    c_act = np.where(gate, c_prop, 0.0)
                    
                    loss = np.sum((e_56_oof[s_va] - c_act)**2)
                    losses.append(loss)
                    
                tot_loss = np.sum(losses)
                if tot_loss < best_loss:
                    best_loss = tot_loss
                    best_p = (alpha, cmax, kappa)
                    
    best_params_per_fold[int(f)] = best_p
    alpha_opt, cmax_opt, kappa_opt = best_p
    print(f"  Fold {f}: Selected (alpha={alpha_opt}, cmax={cmax_opt}, kappa={kappa_opt})")
    
    # Compute OOF gated correction for va_indices
    c_prop_va = alpha_opt * G_VF[va_indices] * np.clip(c_path[va_indices], -cmax_opt, cmax_opt)
    U_va = 2 * c_prop_va * e_56_oof[va_indices] - c_prop_va**2
    sig_U_va = np.abs(c_prop_va) * sigma_disagree[va_indices] + np.abs(c_prop_va)*0.5 + EPS
    gate_va = (U_va - kappa_opt * sig_U_va) > 0
    
    oof_c_gated[va_indices] = np.where(gate_va, c_prop_va, 0.0)
    oof_gate_active[va_indices] = gate_va

sse_before = np.sum(e_56_oof**2)
sse_after  = np.sum((e_56_oof - oof_c_gated)**2)
delta_sse  = sse_after - sse_before

print(f"\nOOF Gated Vector-Field Action Results:")
print(f"  Dev SSE (Stage 56 baseline) : {sse_before:.4f}")
print(f"  Dev SSE (Stage 57 gated)    : {sse_after:.4f}")
print(f"  Delta SSE on Development    : {delta_sse:.4f}")
print(f"  Active Mutations            : {int(oof_gate_active.sum())} / {N_tr} ({oof_gate_active.mean()*100:.1f}%)")

df_gate = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "G_VF": G_VF,
    "c_path": c_path,
    "c_gated": oof_c_gated,
    "gate_active": oof_gate_active.astype(int)
})

csv_path = OUT / "stage57_decision_gate.csv"
df_gate.to_csv(csv_path, index=False)
print(f"Written Gate CSV → {csv_path}")

# Consolidate OOF vector field dataset
merged_vf = df_oof.copy()
merged_vf["c_path"] = c_path
merged_vf["G_VF"] = G_VF
merged_vf["c_gated"] = oof_c_gated
merged_vf["gate_active"] = oof_gate_active.astype(int)
merged_vf.to_csv(OUT / "stage57_oof_vector_field.csv", index=False)
print(f"Written OOF Vector Field CSV → {OUT / 'stage57_oof_vector_field.csv'}")

npz_path = OUT / "stage57_decision_gate.npz"
np.savez_compressed(
    npz_path,
    G_VF=G_VF,
    G_support=G_support,
    G_direction=G_direction,
    G_curvature=G_curvature,
    G_curl=G_curl,
    G_OOD=G_OOD,
    c_gated=oof_c_gated,
    gate_active=oof_gate_active,
    best_params_per_fold=np.array([best_params_per_fold[int(f)] for f in sorted(best_params_per_fold.keys())])
)
print(f"Written Gate NPZ → {npz_path}")

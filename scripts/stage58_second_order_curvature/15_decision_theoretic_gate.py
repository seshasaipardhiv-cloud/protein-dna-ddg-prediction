"""
Stage 58 — Step 15: Second-Order Decision-Theoretic Gate & Safety Model.
Constructs composite gate:
  G_H = G_support * G_sign * G_symmetry * G_stability * G_OOD
Implements Stage 57 residual stratification:
  - Preserves Stage 57 active corrections (does not destroy high-confidence actions)
  - Evaluates conservative second-order curvature on abstained subset
Applies conservative utility criterion:
  U(c) = 2*c*e - c^2
  U_safe = E[U(c)] - kappa * sigma_U > 0
Selects (Cmax, kappa) strictly through nested development CV.
Outputs stage58_decision_gate.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
orth_data = np.load(OUT / "stage58_orthogonalized_signal.npz", allow_pickle=True)
sym_data  = np.load(OUT / "stage58_hessian_symmetry.npz", allow_pickle=True)
unc_data  = np.load(OUT / "stage58_uncertainty.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage58_curvature_consensus.npz", allow_pickle=True)
s57_gate  = np.load("results/stage57/stage57_decision_gate.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

c_H_perp    = orth_data["c_H_perp"].astype(np.float32)
G_symmetry  = sym_data["G_symmetry"].astype(np.float32)
G_stability = unc_data["G_stability"].astype(np.float32)
sigma_H     = unc_data["sigma_H"].astype(np.float32)
agree_2of3  = cons_data["agree_2of3"].astype(np.float32)
G_support   = s57_gate["G_support"].astype(np.float32)
G_OOD       = s57_gate["G_OOD"].astype(np.float32)

folds_tr       = df_oof["fold"].values.astype(int)
e_57_oof       = df_oof["e_57"].values.astype(np.float32)
is_s57_active  = df_oof["is_s57_active"].values.astype(bool)
N              = len(df_oof)
EPS            = 1e-7

# Composite target-free second-order gate
G_H = (G_support * agree_2of3 * G_symmetry * G_stability * G_OOD).astype(np.float32)

print("Composite Second-Order Gate G_H Diagnostics:")
print(f"  G_support   mean : {G_support.mean():.4f}")
print(f"  G_sign      mean : {agree_2of3.mean():.4f}")
print(f"  G_symmetry  mean : {G_symmetry.mean():.4f}")
print(f"  G_stability mean : {G_stability.mean():.4f}")
print(f"  G_OOD       mean : {G_OOD.mean():.4f}")
print(f"  Composite G_H    : {G_H.mean():.4f} (fraction > 0.05: {(G_H > 0.05).mean()*100:.1f}%)")

# Grid search for Cmax and kappa via nested CV
CMAX_GRID  = [0.001, 0.0025, 0.005, 0.0075, 0.010, 0.015, 0.020]
KAPPA_GRID = [0.5, 1.0, 1.5]

best_params_per_fold = {}
oof_c_extra     = np.zeros(N, dtype=np.float32)
oof_gate_active = np.zeros(N, dtype=bool)

for f in np.unique(folds_tr):
    tr_indices = np.where(folds_tr != f)[0]
    va_indices = np.where(folds_tr == f)[0]
    
    sub_folds  = folds_tr[tr_indices]
    sub_unique = np.unique(sub_folds)
    
    best_loss = 1e9
    best_p = (0.005, 1.0)
    
    for cmax in CMAX_GRID:
        for kappa in KAPPA_GRID:
            losses = []
            for sf in sub_unique:
                s_tr = tr_indices[sub_folds != sf]
                s_va = tr_indices[sub_folds == sf]
                
                c_prop = G_H[s_va] * np.clip(c_H_perp[s_va], -cmax, cmax)
                
                # Residual stratification: do not modify Stage 57 active mutations
                c_prop[is_s57_active[s_va]] = 0.0
                
                # Expected utility gate
                U = 2 * c_prop * e_57_oof[s_va] - c_prop**2
                sig_U = np.abs(c_prop) * sigma_H[s_va] + np.abs(c_prop) * 0.5 + EPS
                gate = (U - kappa * sig_U) > 0
                
                c_act = np.where(gate, c_prop, 0.0)
                loss = np.sum((e_57_oof[s_va] - c_act)**2)
                losses.append(loss)
                
            tot_loss = np.sum(losses)
            if tot_loss < best_loss:
                best_loss = tot_loss
                best_p = (cmax, kappa)
                
    best_params_per_fold[int(f)] = best_p
    cmax_opt, kappa_opt = best_p
    print(f"  Fold {f}: Selected (Cmax={cmax_opt}, kappa={kappa_opt})")
    
    # Compute OOF gated correction for va_indices
    c_prop_va = G_H[va_indices] * np.clip(c_H_perp[va_indices], -cmax_opt, cmax_opt)
    c_prop_va[is_s57_active[va_indices]] = 0.0
    
    U_va = 2 * c_prop_va * e_57_oof[va_indices] - c_prop_va**2
    sig_U_va = np.abs(c_prop_va) * sigma_H[va_indices] + np.abs(c_prop_va) * 0.5 + EPS
    gate_va = (U_va - kappa_opt * sig_U_va) > 0
    
    oof_c_extra[va_indices] = np.where(gate_va, c_prop_va, 0.0)
    oof_gate_active[va_indices] = gate_va

sse_before = np.sum(e_57_oof**2)
sse_after  = np.sum((e_57_oof - oof_c_extra)**2)
delta_sse  = sse_after - sse_before

print(f"\nOOF Gated Second-Order Action Results:")
print(f"  Dev SSE (Stage 57 baseline) : {sse_before:.4f}")
print(f"  Dev SSE (Stage 58 gated)    : {sse_after:.4f}")
print(f"  Delta SSE on Development    : {delta_sse:.4f}")
print(f"  Active Mutations            : {int(oof_gate_active.sum())} / {N} ({oof_gate_active.mean()*100:.1f}%)")

df_gate = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "G_H": G_H,
    "c_H_perp": c_H_perp,
    "c_extra": oof_c_extra,
    "gate_active": oof_gate_active.astype(int)
})

csv_path = OUT / "stage58_decision_gate.csv"
df_gate.to_csv(csv_path, index=False)
print(f"Written Decision Gate CSV → {csv_path}")

npz_path = OUT / "stage58_decision_gate.npz"
np.savez_compressed(
    npz_path,
    G_H=G_H,
    c_extra=oof_c_extra,
    gate_active=oof_gate_active,
    best_params_per_fold=np.array([best_params_per_fold[int(f)] for f in sorted(best_params_per_fold.keys())])
)
print(f"Written Decision Gate NPZ → {npz_path}")

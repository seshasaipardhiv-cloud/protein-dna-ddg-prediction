"""
Stage 59 — Step 17: Decision-Theoretic Safety Gate & Residual Stratification.
Constructs composite causal gate:
  G_causal = G_overlap * G_sign
Enforces Stage 57 residual stratification:
  - 100% preserves Stage 57 active corrections (c_prop[is_s57_active] = 0)
Applies expected utility criterion:
  U(c) = 2*c*e_57 - c^2
  U_safe = U(c) - kappa * sigma_U > 0
Selects (Cmax, kappa) via nested cross-validation.
Outputs stage59_decision_gate.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
gate_data = np.load(OUT / "stage59_overlap_gate.npz", allow_pickle=True)
sign_data = np.load(OUT / "stage59_sign_magnitude.npz", allow_pickle=True)
orth_data = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
het_data  = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")

G_overlap     = gate_data["G_overlap"].astype(np.float32)
G_sign        = sign_data["G_sign_dev"].astype(np.float32)
c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
H_g_dev       = het_data["H_g_dev"].astype(np.float32)
e_57          = df_oof["e_57"].values.astype(np.float32)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
folds         = np.array(df_oof["fold"].values, dtype=int)
N             = len(df_oof)
EPS           = 1e-7

# Composite target-free causal gate
G_causal = (G_overlap * G_sign).astype(np.float32)

print("Composite Causal Gate Diagnostics:")
print(f"  G_overlap Mean : {G_overlap.mean():.4f}")
print(f"  G_sign Mean    : {G_sign.mean():.4f}")
print(f"  G_causal Mean  : {G_causal.mean():.4f} (fraction > 0.05: {(G_causal > 0.05).mean()*100:.1f}%)")

# Nested CV grid search for Cmax and kappa
CMAX_GRID  = [0.001, 0.0025, 0.005, 0.0075, 0.010, 0.015, 0.020]
KAPPA_GRID = [0.5, 1.0, 1.5]

best_params_per_fold = {}
oof_c_59        = np.zeros(N, dtype=np.float32)
oof_gate_active = np.zeros(N, dtype=bool)

for f in np.unique(folds):
    tr_indices = np.where(folds != f)[0]
    va_indices = np.where(folds == f)[0]
    
    sub_folds  = folds[tr_indices]
    sub_unique = np.unique(sub_folds)
    
    best_loss = 1e9
    best_p = (0.010, 1.0)
    
    for cmax in CMAX_GRID:
        for kappa in KAPPA_GRID:
            losses = []
            for sf in sub_unique:
                s_tr = tr_indices[sub_folds != sf]
                s_va = tr_indices[sub_folds == sf]
                
                c_prop = G_causal[s_va] * np.clip(c_causal_perp[s_va], -cmax, cmax)
                # Residual stratification: do not modify Stage 57 active mutations
                c_prop[is_s57_active[s_va]] = 0.0
                
                U = 2.0 * c_prop * e_57[s_va] - c_prop**2
                sig_U = np.abs(c_prop) * np.sqrt(H_g_dev[s_va]) + np.abs(c_prop) * 0.5 + EPS
                gate = (U - kappa * sig_U) > 0
                
                c_act = np.where(gate, c_prop, 0.0)
                loss = np.sum((e_57[s_va] - c_act)**2)
                losses.append(loss)
                
            tot_loss = np.sum(losses)
            if tot_loss < best_loss:
                best_loss = tot_loss
                best_p = (cmax, kappa)
                
    best_params_per_fold[int(f)] = best_p
    cmax_opt, kappa_opt = best_p
    print(f"  Fold {f}: Selected (Cmax={cmax_opt}, kappa={kappa_opt})")
    
    # Compute OOF gated correction for va_indices
    c_prop_va = G_causal[va_indices] * np.clip(c_causal_perp[va_indices], -cmax_opt, cmax_opt)
    c_prop_va[is_s57_active[va_indices]] = 0.0
    
    U_va = 2.0 * c_prop_va * e_57[va_indices] - c_prop_va**2
    sig_U_va = np.abs(c_prop_va) * np.sqrt(H_g_dev[va_indices]) + np.abs(c_prop_va) * 0.5 + EPS
    gate_va = (U_va - kappa_opt * sig_U_va) > 0
    
    oof_c_59[va_indices] = np.where(gate_va, c_prop_va, 0.0)
    oof_gate_active[va_indices] = gate_va

sse_before = np.sum(e_57**2)
sse_after  = np.sum((e_57 - oof_c_59)**2)
delta_sse  = sse_after - sse_before

print("\nOOF Gated Causal Action Results:")
print(f"  Dev SSE (Stage 57 baseline) : {sse_before:.4f}")
print(f"  Dev SSE (Stage 59 gated)    : {sse_after:.4f}")
print(f"  Delta SSE on Development    : {delta_sse:.4f}")
print(f"  Active Mutations            : {int(oof_gate_active.sum())} / {N} ({oof_gate_active.mean()*100:.1f}%)")

df_gate = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds,
    "G_causal": G_causal,
    "c_causal_perp": c_causal_perp,
    "c_59_extra": oof_c_59,
    "gate_active": oof_gate_active.astype(int)
})

csv_path = OUT / "stage59_decision_gate.csv"
df_gate.to_csv(csv_path, index=False)
print(f"Written Decision Gate CSV → {csv_path}")

npz_path = OUT / "stage59_decision_gate.npz"
np.savez_compressed(
    npz_path,
    G_causal=G_causal,
    c_59_extra=oof_c_59,
    gate_active=oof_gate_active,
    best_params_per_fold=np.array([best_params_per_fold[int(f)] for f in sorted(best_params_per_fold.keys())])
)
print(f"Written Decision Gate NPZ → {npz_path}")

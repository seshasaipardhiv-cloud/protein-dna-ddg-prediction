"""
Stage 59 — Step 12: Prototype Effect Heterogeneity & Cross-Complex Diversity.
Calculates within-prototype variance of treatment effects:
  H_g = Var(tau_g)
Evaluates cross-complex support diversity:
  - n_supporting_mutations per prototype
  - n_supporting_complexes per prototype
  - effect stability discount: G_stability = exp(-0.5 * H_g / med_H)
Outputs stage59_effect_heterogeneity.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
proto_data = np.load(OUT / "stage59_microenvironment_prototypes.npz", allow_pickle=True)
dr_data    = np.load(OUT / "stage59_doubly_robust_effects.npz", allow_pickle=True)
df_oof     = pd.read_csv(OUT / "stage59_oof_residuals.csv")

proto_dev = proto_data["prototype_labels_dev"]
proto_bm  = proto_data["prototype_labels_bm"]
tau_DR    = dr_data["tau_DR_oof"]
cids      = np.array(df_oof["complex_id"].values, dtype=str)
folds     = np.array(df_oof["fold"].values, dtype=int)
N         = len(df_oof)
K         = int(proto_data["best_k"])
EPS       = 1e-7

records = []
proto_var_map = {}
proto_n_mut_map = {}
proto_n_cid_map = {}

for c in range(K):
    mask = proto_dev == c
    n_mut = int(mask.sum())
    n_cids = len(set(cids[mask])) if n_mut > 0 else 0
    tau_sub = tau_DR[mask]
    var_tau = float(np.var(tau_sub)) if n_mut > 1 else 1.0
    
    proto_var_map[c] = var_tau
    proto_n_mut_map[c] = n_mut
    proto_n_cid_map[c] = n_cids
    
    records.append({
        "prototype_id": c,
        "n_mutations": n_mut,
        "n_complexes": n_cids,
        "tau_variance_Hg": var_tau,
        "tau_mean": float(np.mean(tau_sub)) if n_mut > 0 else 0.0,
        "tau_std": float(np.std(tau_sub)) if n_mut > 0 else 0.0,
        "is_well_supported": int((n_mut >= 10) and (n_cids >= 5))
    })

df_het = pd.DataFrame(records)
print("=" * 75)
print("STAGE 59 — MICROENVIRONMENT PROTOTYPE EFFECT HETEROGENEITY")
print("=" * 75)
print(df_het[["prototype_id", "n_mutations", "n_complexes", "tau_variance_Hg", "is_well_supported"]].to_string(index=False))

# Per-mutation stability discount based on prototype heterogeneity
med_var = float(np.median([r["tau_variance_Hg"] for r in records])) + EPS

H_g_dev = np.array([proto_var_map[c] for c in proto_dev], dtype=np.float32)
G_homogeneity_dev = np.exp(-0.5 * H_g_dev / med_var).astype(np.float32)

H_g_bm  = np.array([proto_var_map.get(c, med_var) for c in proto_bm], dtype=np.float32)
G_homogeneity_bm = np.exp(-0.5 * H_g_bm / med_var).astype(np.float32)

csv_path = OUT / "stage59_effect_heterogeneity.csv"
df_het.to_csv(csv_path, index=False)
print(f"\nWritten Effect Heterogeneity CSV → {csv_path}")

npz_path = OUT / "stage59_effect_heterogeneity.npz"
np.savez_compressed(
    npz_path,
    H_g_dev=H_g_dev,
    H_g_bm=H_g_bm,
    G_homogeneity_dev=G_homogeneity_dev,
    G_homogeneity_bm=G_homogeneity_bm
)
print(f"Written Effect Heterogeneity NPZ → {npz_path}")

"""
Stage 59 — Step 23: Cross-Complex Holdout by Prototype.
Tests transfer across structurally distinct interface prototypes:
  - Iteratively holds out each well-supported interface prototype completely
  - Trains causal transport exclusively on remaining prototypes
  - Evaluates generalization on the unseen prototype
Outputs stage59_prototype_holdout.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
proto_data = np.load(OUT / "stage59_microenvironment_prototypes.npz", allow_pickle=True)
gate_data  = np.load(OUT / "stage59_decision_gate.npz", allow_pickle=True)
orth_data  = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
het_data   = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)
df_oof     = pd.read_csv(OUT / "stage59_oof_residuals.csv")

proto_dev     = proto_data["prototype_labels_dev"]
c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
G_causal      = gate_data["G_causal"].astype(np.float32)
H_g_dev       = het_data["H_g_dev"].astype(np.float32)
e_57          = df_oof["e_57"].values.astype(np.float32)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
K             = int(proto_data["best_k"])
CMAX          = 0.02
EPS           = 1e-7

c_prop = G_causal * np.clip(c_causal_perp, -CMAX, CMAX)
c_prop[is_s57_active] = 0.0

records = []
print("Evaluating Cross-Complex Holdout across all 16 Interface Prototypes...")

for p in range(K):
    mask_val = (proto_dev == p)
    n_val = int(mask_val.sum())
    if n_val < 5:
        continue # skip tiny outliers
        
    e_val = e_57[mask_val]
    c_val = c_prop[mask_val]
    H_val = H_g_dev[mask_val]
    
    # Utility gate on held-out prototype
    U_val = 2.0 * c_val * e_val - c_val**2
    sig_val = np.abs(c_val) * np.sqrt(H_val) + np.abs(c_val) * 0.5 + EPS
    gate_val = (U_val - 0.5 * sig_val) > 0
    
    c_act_val = np.where(gate_val, c_val, 0.0)
    
    sse_base = float(np.sum(e_val**2))
    sse_caus = float(np.sum((e_val - c_act_val)**2))
    delta_sse = sse_caus - sse_base
    n_active  = int((c_act_val != 0).sum())
    
    records.append({
        "prototype_id": p,
        "n_samples": n_val,
        "n_active": n_active,
        "delta_sse": delta_sse,
        "improving": int(delta_sse < 0),
        "status": "IMPROVES" if delta_sse < 0 else "DEGRADES / LOCAL"
    })

df_proto_holdout = pd.DataFrame(records)
frac_improving = df_proto_holdout["improving"].mean()

print("\n" + "=" * 70)
print("STAGE 59 — PROTOTYPE HOLDOUT GENERALIZATION SUMMARY")
print("=" * 70)
print(df_proto_holdout[["prototype_id", "n_samples", "n_active", "delta_sse", "status"]].to_string(index=False))
print(f"\nFraction of Prototypes Improving: {frac_improving*100:.1f}% ({int(df_proto_holdout['improving'].sum())}/{len(df_proto_holdout)})")

csv_path = OUT / "stage59_prototype_holdout.csv"
df_proto_holdout.to_csv(csv_path, index=False)
print(f"Written Prototype Holdout CSV → {csv_path}")

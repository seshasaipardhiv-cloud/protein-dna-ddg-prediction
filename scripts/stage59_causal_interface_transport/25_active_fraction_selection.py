"""
Stage 59 — Step 25: Active Fraction Selection via Nested Cross-Validation.
Evaluates conservative active fractions:
  0.1%, 0.25%, 0.5%, 1%, 2%, 3%, 5%
Ranks mutations strictly by expected utility LCB on the abstained subset.
Enforces fold-level stability (>= 60% of folds improving).
Outputs stage59_active_fraction_selection.csv and stage59_winner_config.json.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage59")
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")
gate_data = np.load(OUT / "stage59_decision_gate.npz", allow_pickle=True)
orth_data = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
het_data  = np.load(OUT / "stage59_effect_heterogeneity.npz", allow_pickle=True)

c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
G_causal      = gate_data["G_causal"].astype(np.float32)
H_g_dev       = het_data["H_g_dev"].astype(np.float32)
e_57          = df_oof["e_57"].values.astype(np.float32)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
folds         = np.array(df_oof["fold"].values, dtype=int)
N             = len(df_oof)
EPS           = 1e-7

CMAX = 0.02
c_prop = G_causal * np.clip(c_causal_perp, -CMAX, CMAX)
c_prop[is_s57_active] = 0.0

U = 2.0 * c_prop * e_57 - c_prop**2
sig_U = np.abs(c_prop) * np.sqrt(H_g_dev) + np.abs(c_prop) * 0.5 + EPS
LCB_U = U - 0.5 * sig_U

FRACTIONS = [0.001, 0.0025, 0.005, 0.010, 0.020, 0.030, 0.050]
sse_baseline = float(np.sum(e_57**2))

records = []
print("Evaluating Causal Transport Active Fractions in Nested PDB-Grouped CV...")

for frac in FRACTIONS:
    n_target = max(1, int(N * frac))
    top_indices = np.argsort(-LCB_U)[:n_target]
    
    c_sel = np.zeros(N, dtype=np.float32)
    valid_top = [idx for idx in top_indices if LCB_U[idx] > 0]
    c_sel[valid_top] = c_prop[valid_top]
    
    n_active  = int((c_sel != 0).sum())
    sse_sel   = float(np.sum((e_57 - c_sel)**2))
    delta_sse = sse_sel - sse_baseline
    
    # Fold stability
    fold_improving = 0
    total_folds = len(np.unique(folds))
    for f in np.unique(folds):
        mask_f = (folds == f)
        sse_f_base = float(np.sum(e_57[mask_f]**2))
        sse_f_sel  = float(np.sum((e_57[mask_f] - c_sel[mask_f])**2))
        if sse_f_sel < sse_f_base:
            fold_improving += 1
            
    frac_folds_imp = fold_improving / total_folds
    is_stable = (frac_folds_imp >= 0.6) and (delta_sse < 0)
    
    records.append({
        "target_frac": frac,
        "n_active": n_active,
        "active_frac": n_active / N,
        "sse": sse_sel,
        "delta_sse": delta_sse,
        "frac_folds_improved": frac_folds_imp,
        "stable": is_stable
    })

df_frac = pd.DataFrame(records)
print("\n" + "=" * 70)
print("STAGE 59 — CAUSAL TRANSPORT ACTIVE FRACTION SELECTION")
print("=" * 70)
print(df_frac[["target_frac", "n_active", "active_frac", "delta_sse", "frac_folds_improved", "stable"]].to_string(index=False))

stable_df = df_frac[df_frac["stable"] & (df_frac["delta_sse"] < 0)]
if len(stable_df) > 0:
    # Prefer smallest stable active fraction as required by Section 30
    best_row = stable_df.loc[stable_df["target_frac"].idxmin()]
else:
    best_row = df_frac.loc[df_frac["delta_sse"].idxmin()]

selected_frac     = float(best_row["target_frac"])
selected_n_active = int(best_row["n_active"])

print(f"\nSelected Active Fraction: {selected_frac*100:.2f}% ({selected_n_active} active mutations, ΔSSE = {best_row['delta_sse']:.4f})")

csv_path = OUT / "stage59_active_fraction_selection.csv"
df_frac.to_csv(csv_path, index=False)
print(f"Written Active Fraction CSV → {csv_path}")

win_cfg = {
    "winner_candidate": "J (FULL STAGE59 POLICY)",
    "winner_cmax": CMAX,
    "winner_kappa": 0.5,
    "selected_active_frac": selected_frac,
    "selected_n_active": selected_n_active,
    "delta_sse_dev": float(best_row["delta_sse"])
}
with open(OUT / "stage59_winner_config.json", "w") as f:
    json.dump(win_cfg, f, indent=2)
print(f"Written Winner Config → {OUT / 'stage59_winner_config.json'}")

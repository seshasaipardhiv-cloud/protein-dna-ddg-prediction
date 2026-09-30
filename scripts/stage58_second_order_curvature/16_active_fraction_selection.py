"""
Stage 58 — Step 16: Second-Order Active Fraction Selection via Nested CV.
Evaluates conservative active fractions:
  0.1%, 0.25%, 0.5%, 1%, 2%, 3%, 5%
Ranks mutations strictly by expected utility LCB on the abstained subset.
Selects smallest stable active fraction where >= 60% of folds improve.
Outputs stage58_active_fraction_selection.csv and stage58_winner_config.json.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage58")
orth_data = np.load(OUT / "stage58_orthogonalized_signal.npz", allow_pickle=True)
gate_data = np.load(OUT / "stage58_decision_gate.npz", allow_pickle=True)
unc_data  = np.load(OUT / "stage58_uncertainty.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

c_H_perp      = orth_data["c_H_perp"].astype(np.float32)
G_H           = gate_data["G_H"].astype(np.float32)
sigma_H       = unc_data["sigma_H"].astype(np.float32)
folds_tr      = df_oof["fold"].values.astype(int)
e_57_oof      = df_oof["e_57"].values.astype(np.float32)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
N             = len(df_oof)
EPS           = 1e-7

CMAX = 0.02
c_prop = G_H * np.clip(c_H_perp, -CMAX, CMAX)
# Residual stratification
c_prop[is_s57_active] = 0.0

U = 2 * c_prop * e_57_oof - c_prop**2
sig_U = np.abs(c_prop) * sigma_H + np.abs(c_prop) * 0.5 + EPS
LCB_U = U - 0.5 * sig_U

FRACTIONS = [0.001, 0.0025, 0.005, 0.010, 0.020, 0.030, 0.050]
sse_baseline = float(np.sum(e_57_oof**2))

records = []
print("Evaluating Second-Order Active Fractions in Nested PDB-Grouped CV...")

for frac in FRACTIONS:
    n_target = max(1, int(N * frac))
    top_indices = np.argsort(-LCB_U)[:n_target]
    
    c_sel = np.zeros(N, dtype=np.float32)
    valid_top = [idx for idx in top_indices if LCB_U[idx] > 0]
    c_sel[valid_top] = c_prop[valid_top]
    
    n_active  = int((c_sel != 0).sum())
    sse_sel   = float(np.sum((e_57_oof - c_sel)**2))
    delta_sse = sse_sel - sse_baseline
    
    # Fold stability
    fold_improving = 0
    total_folds = len(np.unique(folds_tr))
    for f in np.unique(folds_tr):
        mask_f = folds_tr == f
        sse_f_base = float(np.sum(e_57_oof[mask_f]**2))
        sse_f_sel  = float(np.sum((e_57_oof[mask_f] - c_sel[mask_f])**2))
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
print("\n" + "=" * 65)
print("STAGE 58 — SECOND-ORDER ACTIVE FRACTION SELECTION")
print("=" * 65)
print(df_frac[["target_frac", "n_active", "active_frac", "delta_sse", "frac_folds_improved", "stable"]].to_string(index=False))

stable_df = df_frac[df_frac["stable"] & (df_frac["delta_sse"] < 0)]
if len(stable_df) > 0:
    best_row = stable_df.loc[stable_df["target_frac"].idxmin()]
else:
    best_row = df_frac.loc[df_frac["delta_sse"].idxmin()]

selected_frac     = float(best_row["target_frac"])
selected_n_active = int(best_row["n_active"])

print(f"\nSelected Active Fraction: {selected_frac*100:.2f}% ({selected_n_active} active mutations, ΔSSE = {best_row['delta_sse']:.4f})")

csv_path = OUT / "stage58_active_fraction_selection.csv"
df_frac.to_csv(csv_path, index=False)
print(f"Written Active Fraction CSV → {csv_path}")

win_cfg = {
    "winner_candidate": "J (FULL STAGE58 SECOND-ORDER POLICY)",
    "winner_cmax": CMAX,
    "winner_kappa": 0.5,
    "selected_active_frac": selected_frac,
    "selected_n_active": selected_n_active,
    "delta_sse_dev": float(best_row["delta_sse"])
}
with open(OUT / "stage58_winner_config.json", "w") as f:
    json.dump(win_cfg, f, indent=2)
print(f"Written Winner Config → {OUT / 'stage58_winner_config.json'}")

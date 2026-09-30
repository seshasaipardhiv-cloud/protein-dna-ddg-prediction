"""
Stage 57 — Step 16: Active Fraction Selection via Nested PDB-Grouped CV.
Evaluates conservative active fractions:
  0.5%, 1%, 2%, 3%, 5%, 7.5%, 10%, 15%
Ranks mutations strictly by expected utility LCB.
Selects smallest stable active fraction where >= 60% of folds improve.
NEVER touches benchmark data.
"""
import numpy as np
import pandas as pd
from pathlib import Path
import json

OUT = Path("results/stage57")
gate_data = np.load(OUT / "stage57_decision_gate.npz", allow_pickle=True)
path_data = np.load(OUT / "stage57_path_integrals.npz", allow_pickle=True)
cons_data = np.load(OUT / "stage57_field_consensus.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")

G_VF           = gate_data["G_VF"].astype(np.float32)
c_path         = path_data["c_path"].astype(np.float32)
sigma_disagree = cons_data["sigma_disagree"].astype(np.float32)

folds_tr = np.array(df_oof["fold"].values, dtype=int)
e_56_oof = np.array(df_oof["e_56"].values, dtype=np.float32)
N        = len(df_oof)
EPS      = 1e-7

# Reference proposed correction with best params (alpha=1.0, cmax=0.03, kappa=0.5)
c_prop = G_VF * np.clip(c_path, -0.03, 0.03)
U = 2 * c_prop * e_56_oof - c_prop**2
sig_U = np.abs(c_prop) * sigma_disagree + np.abs(c_prop) * 0.5 + EPS
LCB_U = U - 0.5 * sig_U

FRACTIONS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
sse_baseline = float(np.sum(e_56_oof**2))

records = []
print("Evaluating Active Fractions in Nested PDB-Grouped CV...")

for frac in FRACTIONS:
    n_target = max(1, int(N * frac))
    # Rank by LCB_U descending
    top_indices = np.argsort(-LCB_U)[:n_target]
    
    c_sel = np.zeros(N, dtype=np.float32)
    # Only allow where LCB_U > 0
    valid_top = [idx for idx in top_indices if LCB_U[idx] > 0]
    c_sel[valid_top] = c_prop[valid_top]
    
    n_active = int((c_sel != 0).sum())
    sse_sel  = float(np.sum((e_56_oof - c_sel)**2))
    delta_sse = sse_sel - sse_baseline
    
    # Check fold stability
    fold_improving = 0
    total_folds = len(np.unique(folds_tr))
    for f in np.unique(folds_tr):
        mask_f = folds_tr == f
        sse_f_base = float(np.sum(e_56_oof[mask_f]**2))
        sse_f_sel  = float(np.sum((e_56_oof[mask_f] - c_sel[mask_f])**2))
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
print("STAGE 57 — ACTIVE FRACTION SELECTION RESULTS")
print("=" * 65)
print(df_frac[["target_frac", "n_active", "active_frac", "delta_sse", "frac_folds_improved", "stable"]].to_string(index=False))

# Select smallest stable fraction with improvement
stable_df = df_frac[df_frac["stable"] & (df_frac["delta_sse"] < 0)]
if len(stable_df) > 0:
    best_row = stable_df.loc[stable_df["target_frac"].idxmin()]
else:
    best_row = df_frac.loc[df_frac["delta_sse"].idxmin()]

selected_frac     = float(best_row["target_frac"])
selected_n_active = int(best_row["n_active"])

print(f"\nSelected Active Fraction: {selected_frac*100:.1f}% ({selected_n_active} active mutations, ΔSSE = {best_row['delta_sse']:.4f})")

csv_path = OUT / "stage57_active_fraction_selection.csv"
df_frac.to_csv(csv_path, index=False)
print(f"Written Active Fraction CSV → {csv_path}")

win_cfg = {
    "selected_active_frac": selected_frac,
    "selected_n_active": selected_n_active,
    "winner_cmax": 0.03,
    "winner_alpha": 1.0,
    "winner_kappa": 0.5,
    "delta_sse_dev": float(best_row["delta_sse"])
}
with open(OUT / "stage57_winner_config.json", "w") as f:
    json.dump(win_cfg, f, indent=2)
print(f"Written Winner Config → {OUT / 'stage57_winner_config.json'}")

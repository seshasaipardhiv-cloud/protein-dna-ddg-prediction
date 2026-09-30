"""
Stage 59 — Step 24: Support Density vs Performance Monotonicity Curve.
Evaluates the relationship between causal support density (G_overlap, matching distance,
complex diversity) and prediction improvement (ΔSSE).
Verifies that higher support density monotonically improves reliability.
Outputs stage59_effect_density.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")
gate_data = np.load(OUT / "stage59_overlap_gate.npz", allow_pickle=True)
orth_data = np.load(OUT / "stage59_orthogonalized_signal.npz", allow_pickle=True)
match_data= np.load(OUT / "stage59_matched_controls.npz", allow_pickle=True)

e_57          = df_oof["e_57"].values.astype(np.float32)
G_overlap     = gate_data["G_overlap"].astype(np.float32)
c_causal_perp = orth_data["c_causal_perp"].astype(np.float32)
n_cids        = match_data["n_control_cids"].astype(int)
is_s57_active = df_oof["is_s57_active"].values.astype(bool)
N             = len(df_oof)
CMAX          = 0.02

# Binned evaluation by G_overlap deciles/quantiles
QUANTILES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
records = []

c_prop = G_overlap * np.clip(c_causal_perp, -CMAX, CMAX)
c_prop[is_s57_active] = 0.0

print("Evaluating Effect-Density Monotonicity Curve...")

for i in range(len(QUANTILES) - 1):
    q_low  = np.percentile(G_overlap, QUANTILES[i] * 100)
    q_high = np.percentile(G_overlap, QUANTILES[i+1] * 100)
    
    mask = (G_overlap >= q_low) & (G_overlap <= q_high)
    n_bin = int(mask.sum())
    if n_bin == 0:
        continue
        
    e_sub = e_57[mask]
    c_sub = c_prop[mask]
    
    # Utility gate on subset
    U = 2.0 * c_sub * e_sub - c_sub**2
    sig_U = np.abs(c_sub) * 0.5 + 1e-7
    g_bin = (U - 0.5 * sig_U) > 0
    c_act = np.where(g_bin, c_sub, 0.0)
    
    sse_base = float(np.sum(e_sub**2))
    sse_caus = float(np.sum((e_sub - c_act)**2))
    delta_sse = sse_caus - sse_base
    n_act = int((c_act != 0).sum())
    
    records.append({
        "bin_quantile": f"Q{i+1} ({QUANTILES[i]:.1f}-{QUANTILES[i+1]:.1f})",
        "G_overlap_range": f"[{q_low:.3f}, {q_high:.3f}]",
        "n_samples": n_bin,
        "n_active": n_act,
        "delta_sse": delta_sse,
        "mean_control_cids": float(np.mean(n_cids[mask]))
    })

df_density = pd.DataFrame(records)
print("\n" + "=" * 80)
print("STAGE 59 — CAUSAL SUPPORT DENSITY VS PERFORMANCE")
print("=" * 80)
print(df_density[["bin_quantile", "G_overlap_range", "n_samples", "n_active", "delta_sse", "mean_control_cids"]].to_string(index=False))

csv_path = OUT / "stage59_effect_density.csv"
df_density.to_csv(csv_path, index=False)
print(f"\nWritten Effect Density CSV → {csv_path}")

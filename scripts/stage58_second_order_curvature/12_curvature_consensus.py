"""
Stage 58 — Step 12: Curvature Consistency & Consensus Ensemble.
Combines 3 independent second-order estimates:
  1. Low-rank symmetric Hessian model: c_H^(1)
  2. Cross-complex triplet second-difference model: c_H^(2)
  3. Second-order kernel / neighbour analogue model: c_H^(3)
Computes:
  C_H = MAD(c_H^(1), c_H^(2), c_H^(3))
  c_consensus = median(c_H^(1), c_H^(2), c_H^(3)) when >= 2/3 agree in sign.
Abstains (c_consensus = 0) if sign agreement < 2/3.
Outputs stage58_curvature_consensus.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage58")
hess_data = np.load(OUT / "stage58_hessian.npz", allow_pickle=True)
trip_data = np.load(OUT / "stage58_second_order_triplets.npz", allow_pickle=True)
nn_data   = np.load(OUT / "stage58_second_difference_field.npz", allow_pickle=True)
df_oof    = pd.read_csv(OUT / "stage58_oof_residuals.csv")

c1 = hess_data["c_H_lowrank"].astype(np.float32)
c2 = trip_data["c_H_trip"].astype(np.float32)
c3 = nn_data["c_H_NN"].astype(np.float32)
r_H = df_oof["r_H"].values.astype(np.float32)
folds_tr = df_oof["fold"].values.astype(int)
N = len(df_oof)

C_stack = np.column_stack([c1, c2, c3]) # (N, 3)

# ── Sign Agreement ─────────────────────────────────────────────────────────────
signs = np.sign(C_stack)
n_pos = np.sum(signs > 0, axis=1)
n_neg = np.sum(signs < 0, axis=1)
agree_2of3 = (n_pos >= 2) | (n_neg >= 2)

raw_median  = np.median(C_stack, axis=1).astype(np.float32)
c_consensus = np.where(agree_2of3, raw_median, 0.0).astype(np.float32)

# ── Dispersion / MAD ──────────────────────────────────────────────────────────
# MAD = median(|c_k - median(c)|)
devs = np.abs(C_stack - raw_median[:, None])
C_H = np.median(devs, axis=1).astype(np.float32)

corr_cons = np.corrcoef(c_consensus, r_H)[0,1]
print("Curvature Consensus Results:")
print(f"  Total Mutations             : {N}")
print(f"  Mutations with 2/3 agreement: {int(agree_2of3.sum())} ({agree_2of3.mean()*100:.1f}%)")
print(f"  Abstained due to sign split : {int((~agree_2of3).sum())} ({(~agree_2of3).mean()*100:.1f}%)")
print(f"  c_consensus Mean            : {c_consensus.mean():.4f} ± {c_consensus.std():.4f}")
print(f"  Mean Dispersion (MAD C_H)   : {C_H.mean():.4f}")
print(f"  Corr(c_consensus, r_H)      : {corr_cons:.4f}")

df_cons = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_H_1": c1,
    "c_H_2": c2,
    "c_H_3": c3,
    "agree_2of3": agree_2of3.astype(int),
    "c_consensus": c_consensus,
    "C_H_mad": C_H
})

csv_path = OUT / "stage58_curvature_consensus.csv"
df_cons.to_csv(csv_path, index=False)
print(f"Written Curvature Consensus CSV → {csv_path}")

npz_path = OUT / "stage58_curvature_consensus.npz"
np.savez_compressed(
    npz_path,
    c_consensus=c_consensus,
    agree_2of3=agree_2of3,
    C_H_mad=C_H,
    c1=c1,
    c2=c2,
    c3=c3
)
print(f"Written Curvature Consensus NPZ → {npz_path}")

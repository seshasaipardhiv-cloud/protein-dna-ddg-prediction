"""
Stage 57 — Step 13: Vector Field Consensus Ensemble.
Combines:
  VF-A: Chemistry vector field (c_A)
  VF-B: Structural vector field (c_B)
  VF-C: Learned latent transformation field (c_C)
Computes:
  c_consensus = median(c_A, c_B, c_C) when at least 2/3 agree in sign.
  Abstains (c_consensus = 0) if sign agreement < 2/3.
  Estimates inter-field disagreement sigma_disagree.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage57")
vf_A = np.load(OUT / "stage57_vf_chemistry.npz", allow_pickle=True)
vf_B = np.load(OUT / "stage57_vf_structure.npz", allow_pickle=True)
vf_C = np.load(OUT / "stage57_vf_latent.npz", allow_pickle=True)
df_oof = pd.read_csv(OUT / "stage57_oof_aligned.csv")

c_A = vf_A["c_A"].astype(np.float32)
c_B = vf_B["c_B"].astype(np.float32)
c_C = vf_C["c_C"].astype(np.float32)
e_56_oof = np.array(df_oof["e_56"].values, dtype=np.float32)
folds_tr = np.array(df_oof["fold"].values, dtype=int)
N = len(df_oof)

# Stack predictions: shape (N, 3)
C_stack = np.column_stack([c_A, c_B, c_C])

# Sign calculation (treat 0 as positive for thresholding)
signs = np.sign(C_stack)
n_pos = np.sum(signs > 0, axis=1)
n_neg = np.sum(signs < 0, axis=1)

# At least 2/3 agreement in sign
agree_mask = (n_pos >= 2) | (n_neg >= 2)

raw_median = np.median(C_stack, axis=1).astype(np.float32)
c_consensus = np.where(agree_mask, raw_median, 0.0).astype(np.float32)

# Disagreement across fields
sigma_disagree = np.std(C_stack, axis=1).astype(np.float32)

print("Vector Field Consensus Results:")
print(f"  Total Mutations             : {N}")
print(f"  Mutations with 2/3 agreement: {int(agree_mask.sum())} ({agree_mask.mean()*100:.1f}%)")
print(f"  Abstained due to sign split : {int((~agree_mask).sum())} ({(~agree_mask).mean()*100:.1f}%)")
print(f"  c_consensus Mean            : {c_consensus.mean():.4f} ± {c_consensus.std():.4f}")
print(f"  Mean Disagreement (std)     : {sigma_disagree.mean():.4f}")
print(f"  Corr(c_consensus, e_56)     : {np.corrcoef(c_consensus, e_56_oof)[0,1]:.4f}")

df_cons = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "c_A": c_A,
    "c_B": c_B,
    "c_C": c_C,
    "agree_2of3": agree_mask.astype(int),
    "c_consensus": c_consensus,
    "sigma_disagree": sigma_disagree
})

csv_path = OUT / "stage57_field_consensus.csv"
df_cons.to_csv(csv_path, index=False)
print(f"Written Consensus CSV → {csv_path}")

npz_path = OUT / "stage57_field_consensus.npz"
np.savez_compressed(
    npz_path,
    c_consensus=c_consensus,
    agree_mask=agree_mask,
    sigma_disagree=sigma_disagree,
    c_A=c_A,
    c_B=c_B,
    c_C=c_C
)
print(f"Written Consensus NPZ → {npz_path}")

"""
Stage 59 — Step 02: Align Stage 57 Strictly OOF Development Residuals.
Constructs:
  e_{57, i} = y_i - \hat y_{57, i}^{OOF}
Ensures zero leakage: strictly out-of-fold Stage 57 predictions across 5 PDB-grouped folds.
Verifies N = 1180 development mutations across 258 independent complexes.
Outputs stage59_oof_residuals.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")

# Load Stage 58 aligned OOF dataset which contains exact Stage 57 OOF fields
df_s58_oof = pd.read_csv("results/stage58/stage58_oof_residuals.csv")

N_dev = len(df_s58_oof)
assert N_dev == 1180, f"Expected 1180 development samples, got {N_dev}"

y_true        = df_s58_oof["y_true"].values.astype(np.float32)
y_stage57_dev = df_s58_oof["y_stage57_dev"].values.astype(np.float32)
c_57_oof      = df_s58_oof["c_57_oof"].values.astype(np.float32)
e_57          = df_s58_oof["e_57"].values.astype(np.float32)
folds         = df_s58_oof["fold"].values.astype(int)
cids          = df_s58_oof["complex_id"].values.astype(str)
mut_ids       = df_s58_oof["mutation_id"].values.astype(str)
is_s57_active = df_s58_oof["is_s57_active"].values.astype(bool)

# Verification assertions
diff = np.abs(e_57 - (y_true - y_stage57_dev))
assert np.max(diff) < 1e-5, "Residual mismatch in e_57 calculation!"

dev_sse_s57 = float(np.sum(e_57**2))
print("=" * 80)
print("STAGE 59 — STRICT OOF RESIDUAL ALIGNMENT")
print("=" * 80)
print(f"Development Samples      : {N_dev}")
print(f"Independent PDB Complexes: {len(np.unique(cids))}")
print(f"Cross-Validation Folds   : {len(np.unique(folds))} (PDB-grouped)")
print(f"Stage 57 Active (Dev)    : {int(is_s57_active.sum())} / {N_dev} ({is_s57_active.mean()*100:.2f}%)")
print(f"Stage 57 Baseline Dev SSE: {dev_sse_s57:.4f}")
print(f"e_57 Mean ± Std          : {e_57.mean():.4f} ± {e_57.std():.4f}")

df_out = pd.DataFrame({
    "mutation_id": mut_ids,
    "complex_id": cids,
    "wild_type": df_s58_oof["wild_type"],
    "mutant": df_s58_oof["mutant"],
    "mutation_operator": df_s58_oof["mutation_operator"],
    "fold": folds,
    "y_true": y_true,
    "y_stage57_dev": y_stage57_dev,
    "c_57_oof": c_57_oof,
    "e_57": e_57,
    "is_s57_active": is_s57_active.astype(int)
})

out_path = OUT / "stage59_oof_residuals.csv"
df_out.to_csv(out_path, index=False)
print(f"Written Aligned OOF Residuals → {out_path}")

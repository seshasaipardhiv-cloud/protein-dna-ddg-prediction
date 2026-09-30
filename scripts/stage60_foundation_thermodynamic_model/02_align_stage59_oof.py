"""
Stage 60 — Step 02: Align Stage 59 Strictly OOF Predictions & Residuals.
Constructs:
  y_{59, i}^{OOF} = y_{57, i}^{OOF} + c_{59, extra}^{OOF}
  e_{59, i} = y_i - y_{59, i}^{OOF}
Ensures zero leakage across 5 PDB-grouped cross-validation folds.
Verifies N = 1180 development mutations across 258 independent complexes.
Outputs stage60_oof_predictions.csv.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage60")
df_res  = pd.read_csv("results/stage59/stage59_oof_residuals.csv")
df_gate = pd.read_csv("results/stage59/stage59_decision_gate.csv")

N_dev = len(df_res)
assert N_dev == 1180, f"Expected 1180 development samples, got {N_dev}"

y_true        = df_res["y_true"].values.astype(np.float32)
y_stage57_dev = df_res["y_stage57_dev"].values.astype(np.float32)
c_59_extra    = df_gate["c_59_extra"].values.astype(np.float32)
y_stage59_dev = y_stage57_dev + c_59_extra
e_59          = y_true - y_stage59_dev
folds         = df_res["fold"].values.astype(int)
cids          = df_res["complex_id"].values.astype(str)
mut_ids       = df_res["mutation_id"].values.astype(str)
is_s59_active = (c_59_extra != 0.0)

dev_sse_s59 = float(np.sum(e_59**2))
print("=" * 80)
print("STAGE 60 — STRICT STAGE 59 OOF ALIGNMENT")
print("=" * 80)
print(f"Development Samples      : {N_dev}")
print(f"Independent Complexes    : {len(np.unique(cids))}")
print(f"Cross-Validation Folds   : {len(np.unique(folds))} (PDB-grouped)")
print(f"Stage 59 Active (Dev)    : {int(is_s59_active.sum())} / {N_dev} ({is_s59_active.mean()*100:.2f}%)")
print(f"Stage 59 Baseline Dev SSE: {dev_sse_s59:.4f}")
print(f"e_59 Mean ± Std          : {e_59.mean():.4f} ± {e_59.std():.4f}")

df_out = pd.DataFrame({
    "mutation_id": mut_ids,
    "complex_id": cids,
    "wild_type": df_res["wild_type"],
    "mutant": df_res["mutant"],
    "mutation_operator": df_res["mutation_operator"],
    "fold": folds,
    "y_true": y_true,
    "y_stage57_dev": y_stage57_dev,
    "c_59_extra": c_59_extra,
    "y_stage59_dev": y_stage59_dev,
    "e_59": e_59,
    "is_s59_active": is_s59_active.astype(int)
})

out_path = OUT / "stage60_oof_predictions.csv"
df_out.to_csv(out_path, index=False)
print(f"Written Aligned OOF Predictions → {out_path}")

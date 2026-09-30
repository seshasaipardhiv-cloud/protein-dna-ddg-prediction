"""
Stage 56 — Step 04: Build complex-centered residuals with LOO centering.
Produces stage56_centered_residuals.csv with columns:
  mutation_id, pdb_id, raw_residual, complex_median, complex_centered_residual,
  complex_robust_mean, complex_residual_mad
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import median_abs_deviation, trim_mean

OUT = Path("results/stage56")

decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")

# Build the required output format
centered = decomp[[
    "mutation_id", "complex_id", "e_55", "loo_median",
    "loo_mean", "loo_mad", "z_centered", "usable", "n_complex"
]].copy()
centered = centered.rename(columns={
    "complex_id":   "pdb_id",
    "e_55":         "raw_residual",
    "loo_median":   "complex_median",
    "z_centered":   "complex_centered_residual",
    "loo_mean":     "complex_robust_mean",
    "loo_mad":      "complex_residual_mad",
})

# Add trimmed mean as additional robust estimate
records = []
for cid, grp in decomp.groupby("complex_id"):
    grp = grp.reset_index(drop=True)
    for idx, row in grp.iterrows():
        others = grp.loc[grp.index != idx, "e_55"].values
        if len(others) >= 4:
            trim20 = float(trim_mean(others, 0.2))
        elif len(others) >= 2:
            trim20 = float(np.median(others))
        else:
            trim20 = np.nan
        records.append({"mutation_id": row["mutation_id"], "complex_trim20_mean": trim20})

trim_df = pd.DataFrame(records)
centered = centered.merge(trim_df, on="mutation_id", how="left")

# Print summary
print("=" * 60)
print("STAGE 56 — COMPLEX-CENTERED RESIDUALS")
print("=" * 60)
print(f"N mutations       : {len(centered)}")
print(f"N complexes       : {centered['pdb_id'].nunique()}")
print(f"Usable (n≥3)      : {centered['usable'].sum()}")
print(f"\nCentered residual statistics (usable):")
u = centered[centered["usable"]]
print(f"  mean  = {u['complex_centered_residual'].mean():.4f}")
print(f"  std   = {u['complex_centered_residual'].std():.4f}")
print(f"  |z|<0.5 : {(u['complex_centered_residual'].abs()<0.5).mean()*100:.1f}%")
print(f"  |z|<1.0 : {(u['complex_centered_residual'].abs()<1.0).mean()*100:.1f}%")

# Correlation between raw residual and centered
corr = u[["raw_residual", "complex_centered_residual", "complex_median"]].corr()
print(f"\nCorrelation raw↔centered : {u['raw_residual'].corr(u['complex_centered_residual']):.4f}")
print(f"Correlation raw↔b_c      : {u['raw_residual'].corr(u['complex_median']):.4f}")

out_path = OUT / "stage56_centered_residuals.csv"
centered.to_csv(out_path, index=False)
print(f"\nWritten → {out_path}")

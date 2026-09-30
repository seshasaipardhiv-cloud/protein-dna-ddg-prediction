"""
Stage 56 — Step 03: Residual decomposition into complex-level bias and mutation deviation.
e_55 = b_c + delta_i + epsilon_i
"""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import median_abs_deviation

OUT = Path("results/stage56")

oof = pd.read_csv(OUT / "stage56_oof_aligned.csv")

# For each complex, compute statistics using all OTHER mutations (leave-one-out)
records = []
complex_groups = oof.groupby("complex_id")

for cid, grp in complex_groups:
    grp = grp.reset_index(drop=True)
    n = len(grp)
    for idx, row in grp.iterrows():
        others = grp.loc[grp.index != idx, "e_55"]
        if len(others) >= 2:
            loo_median = float(others.median())
            loo_mean   = float(others.mean())
            loo_mad    = float(median_abs_deviation(others, scale="normal"))
        elif len(others) == 1:
            loo_median = float(others.iloc[0])
            loo_mean   = float(others.iloc[0])
            loo_mad    = 0.0
        else:
            loo_median = np.nan
            loo_mean   = np.nan
            loo_mad    = np.nan

        records.append({
            "mutation_id":    row["mutation_id"],
            "complex_id":     cid,
            "fold":           row["fold"],
            "y_true":         row["y_true"],
            "y_stage55_dev":  row["y_stage55_dev"],
            "e_55":           row["e_55"],
            "n_complex":      n,
            "loo_median":     loo_median,
            "loo_mean":       loo_mean,
            "loo_mad":        loo_mad,
            "z_centered":     row["e_55"] - loo_median if not np.isnan(loo_median) else np.nan,
            "usable":         (n >= 3) and (not np.isnan(loo_median)),
        })

decomp = pd.DataFrame(records)

# Also compute full-complex statistics (for informational use only)
complex_stats = (oof.groupby("complex_id")["e_55"]
                 .agg(complex_median="median",
                      complex_mean="mean",
                      complex_std="std",
                      complex_n="count")
                 .reset_index())

decomp = decomp.merge(complex_stats, on="complex_id", how="left")

# Summary
n_usable = decomp["usable"].sum()
n_total  = len(decomp)
n_complexes = decomp["complex_id"].nunique()

print("=" * 60)
print("STAGE 56 — RESIDUAL DECOMPOSITION")
print("=" * 60)
print(f"Total mutations     : {n_total}")
print(f"Usable (n≥3)        : {n_usable}  ({100*n_usable/n_total:.1f}%)")
print(f"Non-usable          : {n_total - n_usable}")
print(f"N complexes         : {n_complexes}")
print(f"\nRaw e_55 stats:")
print(f"  mean={decomp['e_55'].mean():.4f}  std={decomp['e_55'].std():.4f}")
print(f"\nLOO median (b_c) stats:")
us = decomp[decomp["usable"]]
print(f"  mean={us['loo_median'].mean():.4f}  std={us['loo_median'].std():.4f}")
print(f"\nCentered z (delta_i) stats:")
print(f"  mean={us['z_centered'].mean():.4f}  std={us['z_centered'].std():.4f}")
print(f"  |z|>1: {(us['z_centered'].abs()>1).sum()}  |z|>2: {(us['z_centered'].abs()>2).sum()}")

out_path = OUT / "stage56_oof_residual_decomposition.csv"
decomp.to_csv(out_path, index=False)
print(f"\nWritten → {out_path}")

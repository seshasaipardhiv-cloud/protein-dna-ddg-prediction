"""Stage 89 - Pre-analysis: per-mechanism & per-complex error structure."""
import os, numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr

os.makedirs("results/stage89", exist_ok=True)
s76 = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
pstar = pd.read_csv("results/stage88/STAGE88_PSTAR_POOL.csv")
s84bm = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
s84bm = s84bm[s84bm["split"] == "benchmark"].reset_index(drop=True)

# --- A. Per-mechanism analysis on benchmark ---
print("=== Per-mechanism benchmark error ===")
rows = []
for mech, g in s76.groupby("primary_mechanism"):
    r = g["y_true"] - g["y_stage76"]
    pr, _ = pearsonr(g["y_true"], g["y_stage76"]) if len(g)>1 else (0,1)
    rows.append(dict(mech=mech, n=len(g), sse=r.pow(2).sum(),
                     bias=r.mean(), mae=r.abs().mean(), pearson_r=pr))
df_mech = pd.DataFrame(rows).sort_values("sse", ascending=False)
print(df_mech.to_string(index=False))

# --- B. Per-complex mean bias on benchmark ---
cplx_bias_bm = s76.groupby("complex_id").apply(
    lambda g: pd.Series({"bias": (g["y_true"] - g["y_stage76"]).mean(),
                         "n": len(g), "sse": (g["y_true"] - g["y_stage76"]).pow(2).sum()})
).reset_index()
print("\n=== Benchmark complex-level bias distribution ===")
print(cplx_bias_bm["bias"].describe())

sse_orig = cplx_bias_bm["sse"].sum()
sse_if_bias_removed = cplx_bias_bm.apply(
    lambda row: row["sse"] - row["bias"]**2 * row["n"], axis=1
).sum()
print(f"\nSSE if all complex biases removed: {sse_if_bias_removed:.4f} "
      f"(reduction: {sse_orig - sse_if_bias_removed:.4f})")
print(f"That would give R2 = {1 - sse_if_bias_removed / 1444.0118:.4f}")

# --- C. Per-complex bias on P* (training signal) ---
pstar_bias = pstar.groupby("complex_id").apply(
    lambda g: pd.Series({"bias": (g["y_target_corrected"] - g["y_stage76"]).mean(),
                         "n": len(g), "cluster_70": g["cluster_70"].iloc[0],
                         "cluster_30": g["cluster_30"].iloc[0]})
).reset_index()
print(f"\n=== P* per-complex bias: {len(pstar_bias)} complexes ===")
print(pstar_bias["bias"].describe())

# --- D. Sequence features available for bias prediction ---
print("\n=== S84 benchmark sequence feature columns ===")
print(s84bm.columns.tolist())
print(s84bm.describe().to_string())

pstar_bias.to_csv("results/stage89/STAGE89_PSTAR_COMPLEX_BIAS.csv", index=False)
print("\nSaved: results/stage89/STAGE89_PSTAR_COMPLEX_BIAS.csv")

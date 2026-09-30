"""
Stage 56 — Step 07: Build cycle consistency for mutation operators.
Tests: (A→B) + (B→C) ≈ (A→C)
Measures I_cycle = |(d_AB + d_BC) - d_AC|
Low inconsistency = higher trust for relational transfer.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from itertools import permutations

OUT = Path("results/stage56")

op_df    = pd.read_csv(OUT / "stage56_operator_graph.csv")
edge_df  = pd.read_csv(OUT / "stage56_operator_edges.csv")

# Use operator mu_delta_shrunk as the "d" value for each edge A→B
# d_AB = mu_delta of A→B  (expected centered residual change)
op_mu = dict(zip(op_df["operator"], op_df["mu_delta_shrunk"]))
aa_set = set()
for op in op_mu:
    if "→" in op:
        parts = op.split("→")
        aa_set.update(parts)

cycle_records = []
aa_list = sorted(aa_set)

for aa_a in aa_list:
    for aa_b in aa_list:
        if aa_a == aa_b:
            continue
        op_ab = f"{aa_a}→{aa_b}"
        d_ab  = op_mu.get(op_ab, np.nan)
        if np.isnan(d_ab):
            continue

        for aa_c in aa_list:
            if aa_c in (aa_a, aa_b):
                continue
            op_bc = f"{aa_b}→{aa_c}"
            op_ac = f"{aa_a}→{aa_c}"
            d_bc  = op_mu.get(op_bc, np.nan)
            d_ac  = op_mu.get(op_ac, np.nan)
            if np.isnan(d_bc) or np.isnan(d_ac):
                continue

            predicted = d_ab + d_bc
            actual    = d_ac
            i_cycle   = abs(predicted - actual)

            cycle_records.append({
                "aa_a": aa_a,
                "aa_b": aa_b,
                "aa_c": aa_c,
                "op_ab": op_ab,
                "op_bc": op_bc,
                "op_ac": op_ac,
                "d_ab": d_ab,
                "d_bc": d_bc,
                "d_ac": d_ac,
                "predicted_d_ac": predicted,
                "i_cycle": i_cycle,
                "consistent": i_cycle < 0.20,  # threshold
            })

cycle_df = pd.DataFrame(cycle_records)

# Per-operator trust based on cycle consistency
if len(cycle_df) > 0:
    op_cycle_trust = {}
    for op in op_mu:
        if "→" not in op:
            continue
        # All cycles involving this operator as the first or second edge
        mask = (cycle_df["op_ab"] == op) | (cycle_df["op_bc"] == op)
        sub  = cycle_df[mask]
        if len(sub) == 0:
            op_cycle_trust[op] = np.nan
            continue
        op_cycle_trust[op] = float(sub["consistent"].mean())

    op_df["cycle_consistency"] = op_df["operator"].map(op_cycle_trust)

    print("=" * 60)
    print("STAGE 56 — CYCLE CONSISTENCY")
    print("=" * 60)
    print(f"Total triangles tested : {len(cycle_df)}")
    print(f"Consistent (<0.20)     : {cycle_df['consistent'].sum()} ({cycle_df['consistent'].mean()*100:.1f}%)")
    print(f"\nMean I_cycle : {cycle_df['i_cycle'].mean():.4f}")
    print(f"Median I_cycle : {cycle_df['i_cycle'].median():.4f}")
    print(f"\nOperators with high cycle consistency (>0.7):")
    high = op_df[op_df["cycle_consistency"] > 0.7].sort_values("cycle_consistency", ascending=False)
    print(high[["operator","n_mutations","cycle_consistency"]].head(10).to_string(index=False))
else:
    print("No valid triangles found (insufficient operator overlap).")
    cycle_df = pd.DataFrame(columns=["aa_a","aa_b","aa_c","op_ab","op_bc","op_ac",
                                      "d_ab","d_bc","d_ac","predicted_d_ac","i_cycle","consistent"])

cycle_df.to_csv(OUT / "stage56_cycle_consistency.csv", index=False)
op_df.to_csv(OUT / "stage56_operator_graph.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_cycle_consistency.csv'}")
print(f"Updated → {OUT / 'stage56_operator_graph.csv'}")

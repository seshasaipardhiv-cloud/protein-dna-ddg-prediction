"""
Stage 56 — Step 18: Reverse-relation test.
For every learned relation A→B, reverse it to B→A.
The inferred effect should transform consistently (opposite sign).
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("results/stage56")

op_df   = pd.read_csv(OUT / "stage56_operator_graph.csv")
orth    = np.load(OUT / "stage56_orthogonal_signals.npz", allow_pickle=True)
decomp  = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
oof_r   = pd.read_csv("results/stage55/stage55_oof_residuals.csv")

decomp = decomp.merge(
    oof_r[["mutation_id","mutation_operator"]].drop_duplicates(),
    on="mutation_id", how="left"
)
e_55   = orth["e_55"].astype(np.float32)

# Check consistency: if A→B has mu_delta = d, then B→A should have mu_delta ≈ -d
op_mu_map = dict(zip(op_df["operator"], op_df["mu_delta_shrunk"]))

reverse_records = []
for op, mu_ab in op_mu_map.items():
    if "→" not in op:
        continue
    wt, mut = op.split("→")
    rev_op  = f"{mut}→{wt}"
    if rev_op not in op_mu_map:
        continue
    mu_ba   = op_mu_map[rev_op]
    expected_rev = -mu_ab   # Should be approx -d
    residual     = mu_ba - expected_rev
    consistent   = abs(residual) < 0.3

    reverse_records.append({
        "op_ab":          op,
        "op_ba":          rev_op,
        "mu_ab":          float(mu_ab),
        "mu_ba":          float(mu_ba),
        "expected_mu_ba": float(expected_rev),
        "residual":       float(residual),
        "consistent":     consistent,
    })

rev_df = pd.DataFrame(reverse_records)

print("=" * 60)
print("STAGE 56 — REVERSE RELATION TEST")
print("=" * 60)
if len(rev_df) > 0:
    print(f"Operator pairs tested : {len(rev_df)}")
    print(f"Consistent (|res|<0.3): {rev_df['consistent'].sum()} ({rev_df['consistent'].mean()*100:.1f}%)")
    print(f"Mean |residual|       : {rev_df['residual'].abs().mean():.4f}")
    print(f"\nSample (top inconsistent):")
    worst = rev_df.sort_values("residual", key=abs, ascending=False).head(5)
    print(worst[["op_ab","mu_ab","op_ba","mu_ba","residual","consistent"]].to_string(index=False))
else:
    print("No reversible operator pairs found.")

# Reverse-direction performance test
# Apply reversed operator signal instead of forward
oof_r_aligned = oof_r.reset_index(drop=True)
def get_rev_signal(op):
    if "→" not in op:
        return 0.0
    wt, mut = op.split("→")
    rev = f"{mut}→{wt}"
    return op_mu_map.get(rev, 0.0)

r_hat_reversed = np.array([
    get_rev_signal(str(row["mutation_operator"]))
    for _, row in oof_r_aligned.iterrows()
], dtype=np.float32)

trust_g = pd.read_csv(OUT / "stage56_relational_trust.csv")
G_rel = trust_g["G_rel"].values.astype(np.float32)
y_s55 = pd.read_csv("results/stage55/stage55_oof_policy.csv")["y_stage55_dev"].values.astype(np.float32)
y_true = pd.read_csv("results/stage55/stage55_oof_policy.csv")["y_true"].values.astype(np.float32)

import json
with open(OUT / "stage56_winner_config.json") as f:
    winner_cfg = json.load(f)
best_cmax = float(winner_cfg["winner_cmax"])
sse_s55   = float(np.sum((y_true - y_s55)**2))

c_reversed = np.clip(r_hat_reversed * G_rel, -best_cmax, best_cmax)
sse_rev    = float(np.sum((y_true - y_s55 - c_reversed)**2))

print(f"\nReverse-direction SSE : {sse_rev:.4f}")
print(f"Stage 55 baseline SSE : {sse_s55:.4f}")
print(f"ΔSSE (rev vs S55)     : {sse_rev - sse_s55:.4f}")
print(f"Reverse direction HURTS performance: {sse_rev > sse_s55}")

rev_df.to_csv(OUT / "stage56_reverse_relation.csv", index=False)
print(f"\nWritten → {OUT / 'stage56_reverse_relation.csv'}")

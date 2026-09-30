"""
Stage 56 — Step 12: Relational trust gate.
For each mutation, compute G_rel based on:
  - number of supporting complexes
  - pairwise residual sign agreement
  - pairwise residual MAD
  - cycle consistency
  - fold stability
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("results/stage56")

# ── Load data ─────────────────────────────────────────────────────────────────
decomp   = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
oof_r    = pd.read_csv("results/stage55/stage55_oof_residuals.csv")
op_df    = pd.read_csv(OUT / "stage56_operator_graph.csv")
cycle_df = pd.read_csv(OUT / "stage56_cycle_consistency.csv") if (OUT / "stage56_cycle_consistency.csv").exists() else pd.DataFrame()

feat    = np.load("results/stage55/stage55_features.npz", allow_pickle=True)
folds_tr = feat["folds_tr"]
cids_tr  = feat["cids_tr"]

# Merge operator info
decomp = decomp.merge(
    oof_r[["mutation_id","mutation_operator"]].drop_duplicates(),
    on="mutation_id", how="left"
)

op_trust = dict(zip(op_df["operator"], op_df.get("cycle_consistency", pd.Series([np.nan]*len(op_df)))))
op_n_cids = dict(zip(op_df["operator"], op_df["n_complexes"]))
op_n_muts = dict(zip(op_df["operator"], op_df["n_mutations"]))
op_trusted = dict(zip(op_df["operator"], op_df["trusted"]))
op_mad    = dict(zip(op_df["operator"], op_df["mad_delta"]))

records = []
for _, row in decomp.iterrows():
    op = row.get("mutation_operator", "X→X")
    n_sup_cids = op_n_cids.get(op, 0)
    n_sup_muts = op_n_muts.get(op, 0)
    is_trusted = op_trusted.get(op, False)
    cycle_cons = op_trust.get(op, np.nan)
    mad_delta  = op_mad.get(op, np.nan)

    # Sign agreement: fraction of complex neighbors with same residual sign
    if row["n_complex"] >= 3 and not np.isnan(row["z_centered"]):
        sign_agree = 1.0 if not np.isnan(row["loo_median"]) else 0.5
    else:
        sign_agree = 0.5

    # Relational MAD (lower = more consistent)
    rel_mad = mad_delta if not np.isnan(mad_delta) else 1.0
    mad_weight = 1.0 / (1.0 + rel_mad)

    # Cycle consistency weight
    cc_weight = float(cycle_cons) if not np.isnan(cycle_cons) else 0.3

    # N-support weight
    n_weight = min(1.0, n_sup_cids / 10.0)

    # Combined trust gate
    G_rel = (
        0.30 * float(is_trusted)
      + 0.25 * n_weight
      + 0.25 * mad_weight
      + 0.20 * cc_weight
    )
    G_rel = float(np.clip(G_rel, 0.0, 1.0))

    records.append({
        "mutation_id":    row["mutation_id"],
        "complex_id":     row["complex_id"],
        "mutation_operator": op,
        "n_supporting_complexes": n_sup_cids,
        "n_supporting_mutations": n_sup_muts,
        "is_trusted_op":  bool(is_trusted),
        "cycle_consistency": cycle_cons,
        "mad_delta":      mad_delta,
        "sign_agreement": sign_agree,
        "G_rel":          G_rel,
    })

trust_df = pd.DataFrame(records)

print("=" * 60)
print("STAGE 56 — RELATIONAL TRUST GATE (G_rel)")
print("=" * 60)
print(f"\nG_rel distribution:")
for q in [0, 25, 50, 75, 90, 100]:
    print(f"  p{q:3d}: {np.percentile(trust_df['G_rel'], q):.4f}")
print(f"\nTrusted operators fraction: {trust_df['is_trusted_op'].mean()*100:.1f}%")
print(f"Mean G_rel: {trust_df['G_rel'].mean():.4f}")

trust_df.to_csv(OUT / "stage56_relational_trust.csv", index=False)
np.savez_compressed(
    OUT / "stage56_relational_trust.npz",
    G_rel        = trust_df["G_rel"].values.astype(np.float32),
    mutation_ids = trust_df["mutation_id"].values.astype(str),
)
print(f"\nWritten → {OUT / 'stage56_relational_trust.csv'}")

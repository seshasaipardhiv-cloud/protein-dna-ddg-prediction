"""
Stage 56 — Step 02: Align Stage 55 OOF predictions with development data.
Computes e_55_i = y_i - y_hat_55_i^OOF for all development mutations.
NEVER uses in-sample Stage 55 predictions.
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("results/stage56")

# ── Load OOF policy (development fold predictions) ────────────────────────────
oof = pd.read_csv("results/stage55/stage55_oof_policy.csv")
# Columns: mutation_id, complex_id, y_true, y_stage54, policy_action, y_stage55_dev, fold
print("OOF policy shape:", oof.shape)
print("OOF policy cols :", oof.columns.tolist())

# Compute Stage 55 OOF residual
oof["e_55"] = oof["y_true"] - oof["y_stage55_dev"]

# Load training pool for additional metadata
train_pool = pd.read_csv("data/expanded/expanded_train_pool.csv")
print("Train pool shape:", train_pool.shape)
print("Train pool cols :", train_pool.columns.tolist()[:15])

# Load stage55 oof residuals for cross-check (these are stage54-based)
oof_r = pd.read_csv("results/stage55/stage55_oof_residuals.csv")
print("OOF residuals cols:", oof_r.columns.tolist())

# Merge OOF with train pool for metadata
# train_pool uses pdb_id; oof uses complex_id
train_pool = train_pool.rename(columns={"pdb_id": "complex_id"})
oof_enriched = oof.merge(
    train_pool[["complex_id", "mutation", "wild_type", "mutant", "residue_position",
                "protein_chain", "experimental_ddg_normalized"]].drop_duplicates(),
    on="complex_id", how="left"
)

# Also attach operator string if not already present
if "mutation_operator" in oof_r.columns and "mutation_operator" not in oof_enriched.columns:
    oof_enriched = oof_enriched.merge(
        oof_r[["mutation_id", "mutation_operator"]].drop_duplicates(),
        on="mutation_id", how="left"
    )

# If wild_type / mutant still missing from oof, get from oof_r
for col in ["wild_type", "mutant"]:
    if col not in oof_enriched.columns and col in oof_r.columns:
        oof_enriched = oof_enriched.merge(
            oof_r[["mutation_id", col]].drop_duplicates(), on="mutation_id", how="left"
        )

# Ensure mutation_operator
if "mutation_operator" not in oof_enriched.columns:
    # Build from wild_type and mutant
    wt_col = [c for c in ["wild_type_x", "wild_type"] if c in oof_enriched.columns][0]
    mu_col = [c for c in ["mutant_x", "mutant"] if c in oof_enriched.columns][0]
    oof_enriched["mutation_operator"] = (
        oof_enriched[wt_col].fillna("X") + "→" + oof_enriched[mu_col].fillna("X")
    )

# Load features
feat = np.load("results/stage55/stage55_features.npz", allow_pickle=True)
wt_tr    = feat["wt_tr"]
mut_tr   = feat["mut_tr"]
cids_tr  = feat["cids_tr"]
folds_tr = feat["folds_tr"]

# Check alignment
assert len(oof) == len(wt_tr), f"Mismatch: oof={len(oof)}, features={len(wt_tr)}"

# Attach feature indices to oof
oof_aligned = oof.copy()
oof_aligned["feat_wt"]  = wt_tr
oof_aligned["feat_mut"] = mut_tr
oof_aligned["feat_cid"] = cids_tr

# Sanity check
assert (oof_aligned["complex_id"] == oof_aligned["feat_cid"]).all(), \
    "Complex ID mismatch between OOF and features!"

# Summary statistics
print("\nStage 55 OOF Residual Summary:")
print(f"  N mutations : {len(oof_aligned)}")
print(f"  N complexes : {oof_aligned['complex_id'].nunique()}")
print(f"  mean e_55   : {oof_aligned['e_55'].mean():.4f}")
print(f"  std  e_55   : {oof_aligned['e_55'].std():.4f}")
print(f"  SSE_oof     : {(oof_aligned['e_55']**2).sum():.4f}")

out_path = OUT / "stage56_oof_aligned.csv"
oof_aligned.to_csv(out_path, index=False)
print(f"\nWritten → {out_path}")

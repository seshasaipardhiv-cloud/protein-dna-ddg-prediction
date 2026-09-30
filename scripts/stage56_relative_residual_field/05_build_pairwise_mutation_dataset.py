"""
Stage 56 — Step 05: Build pairwise mutation dataset.
Within each development complex, construct mutation pairs (i,j) with:
  X_ij = X_i - X_j
  y_ij = e_i - e_j  (difference residual)
Pairwise training is PDB-grouped: no mutation from validation complex
may appear in any pairwise training pair.
"""
import pandas as pd
import numpy as np
from itertools import combinations
from pathlib import Path

OUT = Path("results/stage56")

# ── Load data ─────────────────────────────────────────────────────────────────
decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
feat   = np.load("results/stage55/stage55_features.npz", allow_pickle=True)

X_tr     = feat["X_tr"]        # (1180, 55)
wt_tr    = feat["wt_tr"]
mut_tr   = feat["mut_tr"]
cids_tr  = feat["cids_tr"]
folds_tr = feat["folds_tr"]

# Build index lookup
idx_map = {cid: [] for cid in np.unique(cids_tr)}
for i, cid in enumerate(cids_tr):
    idx_map[cid].append(i)

# Align decomp with features by complex_id order
# decomp rows should correspond 1-to-1 with feature rows (checked in step 02)
decomp_indexed = decomp.reset_index(drop=True)

# ── Build amino-acid property table ───────────────────────────────────────────
AA_PROPS = {
    'A':{'charge':0,'hydro':1.8,'vol':67,'polar':0,'arom':0,'don':1,'acc':1},
    'R':{'charge':1,'hydro':-4.5,'vol':148,'polar':1,'arom':0,'don':5,'acc':3},
    'N':{'charge':0,'hydro':-3.5,'vol':96,'polar':1,'arom':0,'don':2,'acc':3},
    'D':{'charge':-1,'hydro':-3.5,'vol':91,'polar':1,'arom':0,'don':1,'acc':4},
    'C':{'charge':0,'hydro':2.5,'vol':86,'polar':0,'arom':0,'don':1,'acc':1},
    'E':{'charge':-1,'hydro':-3.5,'vol':109,'polar':1,'arom':0,'don':1,'acc':4},
    'Q':{'charge':0,'hydro':-3.5,'vol':114,'polar':1,'arom':0,'don':2,'acc':3},
    'G':{'charge':0,'hydro':-0.4,'vol':48,'polar':0,'arom':0,'don':1,'acc':1},
    'H':{'charge':0,'hydro':-3.2,'vol':118,'polar':1,'arom':1,'don':2,'acc':3},
    'I':{'charge':0,'hydro':4.5,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'L':{'charge':0,'hydro':3.8,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'K':{'charge':1,'hydro':-3.9,'vol':135,'polar':1,'arom':0,'don':3,'acc':1},
    'M':{'charge':0,'hydro':1.9,'vol':124,'polar':0,'arom':0,'don':1,'acc':1},
    'F':{'charge':0,'hydro':2.8,'vol':135,'polar':0,'arom':1,'don':1,'acc':1},
    'P':{'charge':0,'hydro':-1.6,'vol':90,'polar':0,'arom':0,'don':0,'acc':1},
    'S':{'charge':0,'hydro':-0.8,'vol':73,'polar':1,'arom':0,'don':2,'acc':2},
    'T':{'charge':0,'hydro':-0.7,'vol':93,'polar':1,'arom':0,'don':2,'acc':2},
    'W':{'charge':0,'hydro':-0.9,'vol':163,'polar':0,'arom':1,'don':2,'acc':1},
    'Y':{'charge':0,'hydro':-1.3,'vol':141,'polar':1,'arom':1,'don':2,'acc':2},
    'V':{'charge':0,'hydro':4.2,'vol':105,'polar':0,'arom':0,'don':1,'acc':1},
    'X':{'charge':0,'hydro':0,'vol':0,'polar':0,'arom':0,'don':0,'acc':0},
}
PROP_KEYS = ['charge','hydro','vol','polar','arom','don','acc']

def mutation_delta(wt, mut):
    """Amino-acid property change vector (MUT - WT)."""
    w = AA_PROPS.get(wt, AA_PROPS['X'])
    m = AA_PROPS.get(mut, AA_PROPS['X'])
    return np.array([m[k] - w[k] for k in PROP_KEYS], dtype=np.float32)

# Pre-compute per-mutation deltas
delta_tr = np.array([mutation_delta(wt_tr[i], mut_tr[i]) for i in range(len(wt_tr))], dtype=np.float32)

# ── Build pairwise dataset per fold ──────────────────────────────────────────
all_pairs = []

for fold in sorted(np.unique(folds_tr)):
    # Training indices for this fold: all mutations NOT in fold
    tr_mask = folds_tr != fold
    val_mask = folds_tr == fold

    tr_indices = np.where(tr_mask)[0]
    val_cids   = set(cids_tr[val_mask])

    # Group training indices by complex
    cid_to_tr = {}
    for i in tr_indices:
        cid = cids_tr[i]
        if cid not in cid_to_tr:
            cid_to_tr[cid] = []
        cid_to_tr[cid].append(i)

    fold_pairs = 0
    for cid, indices in cid_to_tr.items():
        if cid in val_cids:
            continue  # strict isolation
        if len(indices) < 2:
            continue

        for idx_i, idx_j in combinations(indices, 2):
            e_i = decomp_indexed.loc[idx_i, "e_55"]
            e_j = decomp_indexed.loc[idx_j, "e_55"]

            # Feature difference
            X_diff   = X_tr[idx_i] - X_tr[idx_j]
            dlt_diff = delta_tr[idx_i] - delta_tr[idx_j]
            y_diff   = e_i - e_j

            all_pairs.append({
                "fold":       fold,
                "cid":        cid,
                "idx_i":      idx_i,
                "idx_j":      idx_j,
                "wt_i":       wt_tr[idx_i],
                "mut_i":      mut_tr[idx_i],
                "wt_j":       wt_tr[idx_j],
                "mut_j":      mut_tr[idx_j],
                "e_i":        e_i,
                "e_j":        e_j,
                "y_diff":     float(y_diff),
                "X_diff":     X_diff.tolist(),
                "dlt_diff":   dlt_diff.tolist(),
            })
            fold_pairs += 1

print(f"Fold {fold}: {fold_pairs} pairs")

pairs_df = pd.DataFrame(all_pairs)
print(f"\nTotal pairs: {len(pairs_df)}")
print(f"Pairs per fold: {pairs_df['fold'].value_counts().sort_index().to_dict()}")
print(f"y_diff stats: mean={pairs_df['y_diff'].mean():.4f} std={pairs_df['y_diff'].std():.4f}")

# Save lightweight version (without full X_diff arrays inline)
pairs_summary = pairs_df.drop(columns=["X_diff", "dlt_diff"])
pairs_summary.to_csv(OUT / "stage56_pairwise_dataset.csv", index=False)

# Save full arrays as npz
np.savez_compressed(
    OUT / "stage56_pairwise_dataset.npz",
    y_diff   = pairs_df["y_diff"].values.astype(np.float32),
    folds    = pairs_df["fold"].values,
    cids     = pairs_df["cid"].values.astype(str),
    idx_i    = pairs_df["idx_i"].values,
    idx_j    = pairs_df["idx_j"].values,
    wt_i     = pairs_df["wt_i"].values.astype(str),
    mut_i    = pairs_df["mut_i"].values.astype(str),
    wt_j     = pairs_df["wt_j"].values.astype(str),
    mut_j    = pairs_df["mut_j"].values.astype(str),
    X_diff   = np.array(pairs_df["X_diff"].tolist(), dtype=np.float32),
    dlt_diff = np.array(pairs_df["dlt_diff"].tolist(), dtype=np.float32),
)
print(f"Written → {OUT / 'stage56_pairwise_dataset.npz'}")
print(f"Written → {OUT / 'stage56_pairwise_dataset.csv'}")

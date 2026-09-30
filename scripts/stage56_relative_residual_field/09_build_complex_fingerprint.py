"""
Stage 56 — Step 09: Build complex fingerprint (target-free features).
No experimental ddG, no residuals, no benchmark labels used.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

OUT = Path("results/stage56")

decomp = pd.read_csv(OUT / "stage56_oof_residual_decomposition.csv")
feat   = np.load("results/stage55/stage55_features.npz", allow_pickle=True)

X_tr     = feat["X_tr"].astype(np.float32)
X_bm     = feat["X_bm"].astype(np.float32)
wt_tr    = feat["wt_tr"]
mut_tr   = feat["mut_tr"]
cids_tr  = feat["cids_tr"]
wt_bm    = feat["wt_bm"]
mut_bm   = feat["mut_bm"]
cids_bm  = feat["cids_bm"]

# ── Build complex fingerprint from structural/sequence features only ───────────
# We aggregate Stage 55 feature space (55 dims) per complex, WITHOUT using labels
def complex_fingerprint_from_X(X, cids):
    """
    For each complex, aggregate mutation features into a complex-level descriptor.
    Uses only predictor features (no labels, no residuals).
    """
    unique_cids = sorted(set(cids))
    records = {}
    for cid in unique_cids:
        mask = cids == cid
        Xc = X[mask]  # features for all mutations in this complex

        # Aggregate: mean, std, min, max per feature dimension
        agg = np.concatenate([
            Xc.mean(axis=0),
            Xc.std(axis=0) if Xc.shape[0] > 1 else np.zeros(X.shape[1]),
            Xc.min(axis=0),
            Xc.max(axis=0),
            np.array([Xc.shape[0]]),  # mutation count
        ])
        records[cid] = agg

    return records

print("Building complex fingerprints from feature aggregation...")
cid_fp_tr = complex_fingerprint_from_X(X_tr, cids_tr)
cid_fp_bm = complex_fingerprint_from_X(X_bm, cids_bm)

# ── Mutation-level Stage 55 prediction statistics per complex ─────────────────
oof_policy = pd.read_csv("results/stage55/stage55_oof_policy.csv")
cid_s55_stats = (oof_policy.groupby("complex_id")["y_stage55_dev"]
                 .agg(s55_mean="mean", s55_std="std", s55_min="min", s55_max="max")
                 .fillna(0).to_dict("index"))

def enrich_fp(fp_dict, cid_s55_dict):
    """Add Stage 55 prediction distribution stats to fingerprint."""
    result = {}
    for cid, arr in fp_dict.items():
        s55 = cid_s55_dict.get(cid, {})
        extra = np.array([
            s55.get("s55_mean", 0.0),
            s55.get("s55_std",  0.0),
            s55.get("s55_min",  0.0),
            s55.get("s55_max",  0.0),
        ])
        result[cid] = np.concatenate([arr, extra])
    return result

cid_fp_tr = enrich_fp(cid_fp_tr, cid_s55_stats)
cid_fp_bm = enrich_fp(cid_fp_bm, cid_s55_stats)

# Mutation-level fingerprint: replicate complex fingerprint for each mutation
def expand_fp(fp_dict, cids):
    return np.array([fp_dict.get(cid, np.zeros(len(next(iter(fp_dict.values()))))) 
                     for cid in cids], dtype=np.float32)

Xc_tr = expand_fp(cid_fp_tr, cids_tr)  # (1180, fp_dim)
Xc_bm = expand_fp(cid_fp_bm, cids_bm)  # (976,  fp_dim)

print(f"Complex fingerprint dim: {Xc_tr.shape[1]}")
print(f"Training complexes      : {len(cid_fp_tr)}")
print(f"Benchmark complexes     : {len(cid_fp_bm)}")

# Save
np.savez_compressed(
    OUT / "stage56_complex_fingerprint.npz",
    Xc_tr   = Xc_tr,
    Xc_bm   = Xc_bm,
    cids_tr = cids_tr.astype(str),
    cids_bm = cids_bm.astype(str),
)
print(f"Written → {OUT / 'stage56_complex_fingerprint.npz'}")

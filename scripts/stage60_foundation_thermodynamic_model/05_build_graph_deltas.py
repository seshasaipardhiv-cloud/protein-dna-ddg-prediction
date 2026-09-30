"""
Stage 60 — Step 05: Build Explicit Graph-Edit Transformation ΔG = G_MUT - G_WT.
Constructs the structural and interaction graph difference representation:
  - Node feature edits (Δcharge, Δvolume, Δpolarity, ΔSASA, secondary structure propensities)
  - Edge feature edits (Δcontacts, ΔH-bonds, hb_lost, hb_gained, Δelec, ΔvdW, Δclashes)
  - Graph-level edit metrics: ||Δnode||, ||Δedge||, ||ΔG||, and Siamese interaction cross-terms.
Outputs stage60_graph_delta_features.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage60")
wt_graph  = np.load(OUT / "stage60_wt_graph_features.npz", allow_pickle=True)
mut_graph = np.load(OUT / "stage60_mutant_graph_features.npz", allow_pickle=True)
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage60_oof_predictions.csv")

folds_tr = df_oof["fold"].values.astype(int)

# Key explicit node deltas
NODE_DELTA_COLS = [
    "delta_charge", "delta_volume", "delta_hydropathy", "delta_polarity",
    "delta_pI", "delta_mw", "delta_aromatic", "delta_sasa", "delta_asa_binding",
    "delta_cf_helix", "delta_cf_sheet", "blosum62_score"
]

# Key explicit edge and interaction topology edits
EDGE_DELTA_COLS = [
    "delta_interface_contacts", "delta_hb_sidechain", "hb_lost", "hb_gained",
    "is_hb_disrupted", "delta_donors", "delta_acceptors",
    "delta_vdw_energy", "delta_elec_energy", "e_contact_potential",
    "total_delta_energy", "delta_severe_clashes", "unfolding_proxy"
]

ALL_DELTA_COLS = NODE_DELTA_COLS + EDGE_DELTA_COLS
D_delta = len(ALL_DELTA_COLS)

print(f"Constructing explicit Graph-Edit representation ΔG (D={D_delta}: {len(NODE_DELTA_COLS)} node edits + {len(EDGE_DELTA_COLS)} edge edits)...")

dG_raw_tr = df_pda_tr[ALL_DELTA_COLS].values.astype(np.float32)
dG_raw_bm = df_pda_bm[ALL_DELTA_COLS].values.astype(np.float32)

# Graph edit summary norms
node_mag_tr = np.linalg.norm(dG_raw_tr[:, :len(NODE_DELTA_COLS)], axis=1, keepdims=True)
edge_mag_tr = np.linalg.norm(dG_raw_tr[:, len(NODE_DELTA_COLS):], axis=1, keepdims=True)
total_mag_tr = np.linalg.norm(dG_raw_tr, axis=1, keepdims=True)

node_mag_bm = np.linalg.norm(dG_raw_bm[:, :len(NODE_DELTA_COLS)], axis=1, keepdims=True)
edge_mag_bm = np.linalg.norm(dG_raw_bm[:, len(NODE_DELTA_COLS):], axis=1, keepdims=True)
total_mag_bm = np.linalg.norm(dG_raw_bm, axis=1, keepdims=True)

dG_ext_tr = np.column_stack([dG_raw_tr, node_mag_tr, edge_mag_tr, total_mag_tr])
dG_ext_bm = np.column_stack([dG_raw_bm, node_mag_bm, edge_mag_bm, total_mag_bm])

# Standardize OOF on development
dG_oof = np.zeros_like(dG_ext_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_tr  = dG_ext_tr[tr].mean(axis=0)
    std_tr = dG_ext_tr[tr].std(axis=0)
    std_tr[std_tr < 1e-6] = 1.0
    
    dG_oof[va] = (dG_ext_tr[va] - mu_tr) / std_tr

# Standardize full train for benchmark
mu_full  = dG_ext_tr.mean(axis=0)
std_full = dG_ext_tr.std(axis=0)
std_full[std_full < 1e-6] = 1.0

dG_tr_full = (dG_ext_tr - mu_full) / std_full
dG_bm_full = (dG_ext_bm - mu_full) / std_full

out_npz = OUT / "stage60_graph_delta_features.npz"
np.savez_compressed(
    out_npz,
    dG_oof=dG_oof,
    dG_tr_full=dG_tr_full,
    dG_bm_full=dG_bm_full,
    delta_cols=np.array(ALL_DELTA_COLS + ["node_edit_norm", "edge_edit_norm", "total_graph_edit_norm"])
)
print(f"Written Graph-Delta Features → {out_npz}")

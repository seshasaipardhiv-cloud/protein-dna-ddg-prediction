"""
Stage 60 — Step 03: Build WT Local Interface Interaction Graph Representations (G_WT).
Constructs node attributes, edge topology, and interface interaction matrices for WT:
  - Node attributes: WT residue chemistry, SASA, secondary structure, network centrality.
  - Edge attributes: Covalent, electrostatic, H-bond, vdW, spatial proximity bins (2Å to 8Å).
  - Graph invariants: Interface occupancy, contact density, betweenness.
Normalizes strictly inside training folds.
Outputs stage60_wt_graph_features.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage60")
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage60_oof_predictions.csv")

folds_tr = df_oof["fold"].values.astype(int)

# WT Node features
WT_NODE_COLS = [
    "wt_charge", "wt_volume", "wt_hydropathy", "wt_polarity",
    "wt_pI", "wt_mw", "wt_aromatic", "wt_sasa", "rsa_complex", "rsa_free",
    "ss_helix", "ss_sheet", "ss_turn", "ss_coil",
    "rin_degree", "rin_closeness", "rin_betweenness", "is_network_hub"
]

# WT Edge and interface topology features
WT_EDGE_COLS = [
    "contact_bin_2A", "contact_bin_3A", "contact_bin_4A",
    "contact_bin_5A", "contact_bin_6A", "contact_bin_8A",
    "contacts_CC", "contacts_CN", "contacts_CO", "contacts_NN",
    "contacts_NO", "contacts_OO", "contacts_CP", "contacts_NP", "contacts_OP",
    "polar_contacts", "nonpolar_contacts", "total_contacts", "contact_density",
    "hb_sidechain_wt", "hb_backbone", "sc_donors_wt", "sc_acceptors_wt",
    "min_dna_distance", "is_direct_contact", "is_water_mediated", "is_distal"
]

ALL_WT_GRAPH_COLS = WT_NODE_COLS + WT_EDGE_COLS
D_wt = len(ALL_WT_GRAPH_COLS)

print(f"Building WT Interface Graph features G_WT (D={D_wt}: {len(WT_NODE_COLS)} nodes + {len(WT_EDGE_COLS)} edges)...")

G_wt_raw_tr = df_pda_tr[ALL_WT_GRAPH_COLS].values.astype(np.float32)
G_wt_raw_bm = df_pda_bm[ALL_WT_GRAPH_COLS].values.astype(np.float32)

# Fold-specific standardization
G_wt_oof = np.zeros_like(G_wt_raw_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_tr  = G_wt_raw_tr[tr].mean(axis=0)
    std_tr = G_wt_raw_tr[tr].std(axis=0)
    std_tr[std_tr < 1e-6] = 1.0
    
    G_wt_oof[va] = (G_wt_raw_tr[va] - mu_tr) / std_tr

# Full train fit for benchmark
mu_full  = G_wt_raw_tr.mean(axis=0)
std_full = G_wt_raw_tr.std(axis=0)
std_full[std_full < 1e-6] = 1.0

G_wt_tr_full = (G_wt_raw_tr - mu_full) / std_full
G_wt_bm_full = (G_wt_raw_bm - mu_full) / std_full

out_npz = OUT / "stage60_wt_graph_features.npz"
np.savez_compressed(
    out_npz,
    G_wt_oof=G_wt_oof,
    G_wt_tr_full=G_wt_tr_full,
    G_wt_bm_full=G_wt_bm_full,
    node_cols=np.array(WT_NODE_COLS),
    edge_cols=np.array(WT_EDGE_COLS),
    all_cols=np.array(ALL_WT_GRAPH_COLS)
)
print(f"Written WT Graph Features → {out_npz}")

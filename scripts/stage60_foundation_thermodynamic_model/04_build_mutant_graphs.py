"""
Stage 60 — Step 04: Build Mutant Interface Graph Representations (G_MUT).
Constructs node attributes, edge topology, and interface interaction matrices for the Mutant state:
  - Node attributes: Mutant residue chemistry, SASA, secondary structure propensities.
  - Edge attributes: Induced contact changes, H-bond capacity, electrostatic shifts, vdW energy.
Outputs stage60_mutant_graph_features.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage60")
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage60_oof_predictions.csv")

folds_tr = df_oof["fold"].values.astype(int)

# Mutant Node features
MUT_NODE_COLS = [
    "mut_charge", "mut_volume", "mut_hydropathy", "mut_polarity",
    "mut_pI", "mut_mw", "mut_aromatic", "mut_sasa", "delta_sasa", "delta_asa_binding",
    "delta_cf_helix", "delta_cf_sheet"
]

# Mutant Edge and interface topology features
MUT_EDGE_COLS = [
    "delta_interface_contacts", "delta_hb_sidechain", "hb_sidechain_mut",
    "hb_lost", "hb_gained", "is_hb_disrupted", "sc_donors_mut", "sc_acceptors_mut",
    "delta_donors", "delta_acceptors", "delta_vdw_energy", "delta_elec_energy",
    "e_contact_potential", "total_delta_energy", "delta_severe_clashes", "unfolding_proxy"
]

ALL_MUT_GRAPH_COLS = MUT_NODE_COLS + MUT_EDGE_COLS
D_mut = len(ALL_MUT_GRAPH_COLS)

print(f"Building Mutant Interface Graph features G_MUT (D={D_mut}: {len(MUT_NODE_COLS)} nodes + {len(MUT_EDGE_COLS)} edges)...")

G_mut_raw_tr = df_pda_tr[ALL_MUT_GRAPH_COLS].values.astype(np.float32)
G_mut_raw_bm = df_pda_bm[ALL_MUT_GRAPH_COLS].values.astype(np.float32)

# Fold-specific standardization
G_mut_oof = np.zeros_like(G_mut_raw_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_tr  = G_mut_raw_tr[tr].mean(axis=0)
    std_tr = G_mut_raw_tr[tr].std(axis=0)
    std_tr[std_tr < 1e-6] = 1.0
    
    G_mut_oof[va] = (G_mut_raw_tr[va] - mu_tr) / std_tr

# Full train fit for benchmark
mu_full  = G_mut_raw_tr.mean(axis=0)
std_full = G_mut_raw_tr.std(axis=0)
std_full[std_full < 1e-6] = 1.0

G_mut_tr_full = (G_mut_raw_tr - mu_full) / std_full
G_mut_bm_full = (G_mut_raw_bm - mu_full) / std_full

out_npz = OUT / "stage60_mutant_graph_features.npz"
np.savez_compressed(
    out_npz,
    G_mut_oof=G_mut_oof,
    G_mut_tr_full=G_mut_tr_full,
    G_mut_bm_full=G_mut_bm_full,
    node_cols=np.array(MUT_NODE_COLS),
    edge_cols=np.array(MUT_EDGE_COLS),
    all_cols=np.array(ALL_MUT_GRAPH_COLS)
)
print(f"Written Mutant Graph Features → {out_npz}")

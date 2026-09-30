"""
Stage 59 — Step 04: Build Separate WT Background Context and Mutant State.
Constructs two explicit state representations:
  1. M_WT (Background Interface Context): Interaction topology, radial contact hierarchy,
     geometry, packing, secondary structure, network centrality, and WT residue chemistry.
  2. M_MUT (Mutated State): Mutant residue properties, mutant SASA, mutant H-bond capacity,
     and induced conformational/energetic shifts.
Outputs stage59_wt_mutation_states.npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")

folds_tr = df_oof["fold"].values.astype(int)

# ── 1. Define WT Background Features (B) ───────────────────────────────────────
WT_COLS = [
    # Interaction topology
    "total_contacts", "contacts_CC", "contacts_CN", "contacts_CO",
    "contacts_NN", "contacts_NO", "contacts_OO", "contacts_CP",
    "contacts_NP", "contacts_OP", "polar_contacts", "nonpolar_contacts",
    "contact_density", "is_direct_contact", "is_water_mediated", "is_distal",
    # Radial contact distribution
    "contact_bin_2A", "contact_bin_3A", "contact_bin_4A",
    "contact_bin_5A", "contact_bin_6A", "contact_bin_8A",
    # Geometry and packing
    "min_dna_distance", "rsa_complex", "rsa_free", "wt_sasa", "interface_exclusion",
    "is_buried_complex", "is_exposed_complex", "is_interface_buried",
    # Secondary structure and graph network
    "ss_helix", "ss_sheet", "ss_turn", "ss_coil",
    "rin_degree", "rin_closeness", "rin_betweenness", "is_network_hub",
    # WT H-bond donors/acceptors
    "hb_sidechain_wt", "hb_backbone", "sc_donors_wt", "sc_acceptors_wt",
    # WT residue biochemical state
    "wt_hydropathy", "wt_polarity", "wt_volume", "wt_charge",
    "wt_pI", "wt_mw", "wt_aromatic"
]

# ── 2. Define Mutant State Features ────────────────────────────────────────────
MUT_COLS = [
    "mut_sasa", "hb_sidechain_mut", "sc_donors_mut", "sc_acceptors_mut",
    "mut_hydropathy", "mut_polarity", "mut_volume", "mut_charge",
    "mut_pI", "mut_mw", "mut_aromatic"
]

print(f"Building WT background state B (D={len(WT_COLS)}) and MUT state (D={len(MUT_COLS)})...")

B_raw_tr = df_pda_tr[WT_COLS].values.astype(np.float32)
B_raw_bm = df_pda_bm[WT_COLS].values.astype(np.float32)

MUT_raw_tr = df_pda_tr[MUT_COLS].values.astype(np.float32)
MUT_raw_bm = df_pda_bm[MUT_COLS].values.astype(np.float32)

# Standardize OOF on development
B_oof = np.zeros_like(B_raw_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_b  = B_raw_tr[tr].mean(axis=0)
    std_b = B_raw_tr[tr].std(axis=0)
    std_b[std_b < 1e-6] = 1.0
    
    B_oof[va] = (B_raw_tr[va] - mu_b) / std_b

# Standardize full train for benchmark
mu_b_full  = B_raw_tr.mean(axis=0)
std_b_full = B_raw_tr.std(axis=0)
std_b_full[std_b_full < 1e-6] = 1.0

B_tr_full = (B_raw_tr - mu_b_full) / std_b_full
B_bm_full = (B_raw_bm - mu_b_full) / std_b_full

out_npz = OUT / "stage59_wt_mutation_states.npz"
np.savez_compressed(
    out_npz,
    B_oof=B_oof,
    B_tr_full=B_tr_full,
    B_bm_full=B_bm_full,
    B_feature_names=np.array(WT_COLS),
    MUT_raw_tr=MUT_raw_tr,
    MUT_raw_bm=MUT_raw_bm,
    MUT_feature_names=np.array(MUT_COLS)
)
print(f"Written WT/MUT States → {out_npz}")

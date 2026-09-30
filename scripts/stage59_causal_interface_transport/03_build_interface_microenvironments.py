"""
Stage 59 — Step 03: Build Local Interface Microenvironment Descriptors.
Constructs radial hierarchy (2Å, 3Å, 4Å, 5Å, 6Å, 8Å), interaction topology,
geometric packing, energetics, and structural state features centered on the interface.
Fits scalers strictly inside training folds (and full-train scaler for benchmark).
Outputs stage59_microenvironment_features.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
df_oof = pd.read_csv(OUT / "stage59_oof_residuals.csv")
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")

folds_tr = df_oof["fold"].values.astype(int)
N_tr     = len(df_oof)
N_bm     = len(df_pda_bm)

# Define microenvironment feature subsets
TOPOLOGY_COLS = [
    "total_contacts", "contacts_CC", "contacts_CN", "contacts_CO",
    "contacts_NN", "contacts_NO", "contacts_OO", "contacts_CP",
    "contacts_NP", "contacts_OP", "polar_contacts", "nonpolar_contacts",
    "contact_density", "is_direct_contact", "is_water_mediated", "is_distal"
]

RADIAL_COLS = [
    "contact_bin_2A", "contact_bin_3A", "contact_bin_4A",
    "contact_bin_5A", "contact_bin_6A", "contact_bin_8A"
]

GEOMETRY_COLS = [
    "min_dna_distance", "rsa_complex", "rsa_free", "delta_asa_binding",
    "wt_sasa", "mut_sasa", "delta_sasa", "interface_exclusion",
    "is_buried_complex", "is_exposed_complex", "is_interface_buried"
]

STRUCTURE_COLS = [
    "ss_helix", "ss_sheet", "ss_turn", "ss_coil", "delta_cf_helix", "delta_cf_sheet",
    "rin_degree", "rin_closeness", "rin_betweenness", "is_network_hub"
]

ENERGY_COLS = [
    "delta_vdw_energy", "delta_elec_energy", "e_contact_potential",
    "total_delta_energy", "raw_severe_clashes", "relaxed_severe_clashes",
    "delta_severe_clashes", "unfolding_proxy"
]

HBOND_COLS = [
    "hb_sidechain_wt", "hb_sidechain_mut", "delta_hb_sidechain", "hb_backbone",
    "hb_total", "hb_lost", "hb_gained", "is_hb_disrupted", "sc_donors_wt",
    "sc_donors_mut", "delta_donors", "sc_acceptors_wt", "sc_acceptors_mut", "delta_acceptors"
]

ALL_MICRO_COLS = TOPOLOGY_COLS + RADIAL_COLS + GEOMETRY_COLS + STRUCTURE_COLS + ENERGY_COLS + HBOND_COLS
D_micro = len(ALL_MICRO_COLS)

print(f"Selected {D_micro} microenvironment features across 6 domains:")
print(f"  Topology    : {len(TOPOLOGY_COLS)}")
print(f"  Radial      : {len(RADIAL_COLS)} (2Å to 8Å)")
print(f"  Geometry    : {len(GEOMETRY_COLS)}")
print(f"  Structure   : {len(STRUCTURE_COLS)}")
print(f"  Energetics  : {len(ENERGY_COLS)}")
print(f"  H-bonds     : {len(HBOND_COLS)}")

X_raw_tr = df_pda_tr[ALL_MICRO_COLS].values.astype(np.float32)
X_raw_bm = df_pda_bm[ALL_MICRO_COLS].values.astype(np.float32)

# Standardize OOF on development
X_micro_oof = np.zeros_like(X_raw_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_tr  = X_raw_tr[tr].mean(axis=0)
    std_tr = X_raw_tr[tr].std(axis=0)
    std_tr[std_tr < 1e-6] = 1.0
    
    X_micro_oof[va] = (X_raw_tr[va] - mu_tr) / std_tr

# Standardize full train for benchmark
mu_full  = X_raw_tr.mean(axis=0)
std_full = X_raw_tr.std(axis=0)
std_full[std_full < 1e-6] = 1.0

X_micro_tr_full = (X_raw_tr - mu_full) / std_full
X_micro_bm_full = (X_raw_bm - mu_full) / std_full

# Save CSV summary
df_summary = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "contact_density_norm": X_micro_oof[:, ALL_MICRO_COLS.index("contact_density")],
    "min_dna_dist_norm": X_micro_oof[:, ALL_MICRO_COLS.index("min_dna_distance")],
    "wt_sasa_norm": X_micro_oof[:, ALL_MICRO_COLS.index("wt_sasa")],
    "rin_degree_norm": X_micro_oof[:, ALL_MICRO_COLS.index("rin_degree")]
})
csv_path = OUT / "stage59_microenvironment_features.csv"
df_summary.to_csv(csv_path, index=False)
print(f"Written Microenvironment Summary CSV → {csv_path}")

npz_path = OUT / "stage59_microenvironment_features.npz"
np.savez_compressed(
    npz_path,
    X_micro_oof=X_micro_oof,
    X_micro_tr_full=X_micro_tr_full,
    X_micro_bm_full=X_micro_bm_full,
    feature_names=np.array(ALL_MICRO_COLS),
    mu_full=mu_full,
    std_full=std_full
)
print(f"Written Microenvironment NPZ → {npz_path}")

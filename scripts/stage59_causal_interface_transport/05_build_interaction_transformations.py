"""
Stage 59 — Step 05: Build Mutation-Induced Interaction Transformation (ΔM).
Computes the explicit physical and interaction shift:
  ΔM = M_MUT - M_WT
Captures:
  - Δinterface contacts, ΔH-bonds, hb_lost, hb_gained, H-bond disruption
  - Δcharge, Δvolume, Δhydropathy, Δpolarity, ΔpI, Δmw, Δaromatic
  - Δvdw_energy, Δelec_energy, contact potential, total delta energy
  - Δsevere_clashes, unfolding proxy, Δsasa, Δasa_binding, secondary structure shifts
Normalizes strictly inside training folds.
Outputs stage59_interaction_transformations.csv and .npz.
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("results/stage59")
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage59_oof_residuals.csv")

folds_tr = df_oof["fold"].values.astype(int)

DELTA_M_COLS = [
    # Contact and H-bond transformations
    "delta_interface_contacts", "delta_hb_sidechain", "hb_lost", "hb_gained",
    "is_hb_disrupted", "delta_donors", "delta_acceptors",
    # Biochemical transformations
    "delta_charge", "delta_volume", "delta_hydropathy", "delta_polarity",
    "delta_pI", "delta_mw", "delta_aromatic", "blosum62_score",
    # Energetic and stability shifts
    "delta_vdw_energy", "delta_elec_energy", "e_contact_potential",
    "total_delta_energy", "delta_severe_clashes", "unfolding_proxy",
    # Surface and structural shifts
    "delta_sasa", "delta_asa_binding", "delta_cf_helix", "delta_cf_sheet"
]

D_delta = len(DELTA_M_COLS)
print(f"Building interaction transformation ΔM with {D_delta} features...")

dM_raw_tr = df_pda_tr[DELTA_M_COLS].values.astype(np.float32)
dM_raw_bm = df_pda_bm[DELTA_M_COLS].values.astype(np.float32)

# Standardize OOF on development
dM_oof = np.zeros_like(dM_raw_tr)
for f in np.unique(folds_tr):
    tr = folds_tr != f
    va = folds_tr == f
    
    mu_dm  = dM_raw_tr[tr].mean(axis=0)
    std_dm = dM_raw_tr[tr].std(axis=0)
    std_dm[std_dm < 1e-6] = 1.0
    
    dM_oof[va] = (dM_raw_tr[va] - mu_dm) / std_dm

# Standardize full train for benchmark
mu_dm_full  = dM_raw_tr.mean(axis=0)
std_dm_full = dM_raw_tr.std(axis=0)
std_dm_full[std_dm_full < 1e-6] = 1.0

dM_tr_full = (dM_raw_tr - mu_dm_full) / std_dm_full
dM_bm_full = (dM_raw_bm - mu_dm_full) / std_dm_full

# Save CSV
df_summary = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "complex_id": df_oof["complex_id"],
    "fold": folds_tr,
    "delta_charge": df_pda_tr["delta_charge"].values,
    "delta_volume": df_pda_tr["delta_volume"].values,
    "total_delta_energy": df_pda_tr["total_delta_energy"].values,
    "delta_sasa": df_pda_tr["delta_sasa"].values
})
csv_path = OUT / "stage59_interaction_transformations.csv"
df_summary.to_csv(csv_path, index=False)
print(f"Written Interaction Transformations CSV → {csv_path}")

npz_path = OUT / "stage59_interaction_transformations.npz"
np.savez_compressed(
    npz_path,
    dM_oof=dM_oof,
    dM_tr_full=dM_tr_full,
    dM_bm_full=dM_bm_full,
    dM_feature_names=np.array(DELTA_M_COLS),
    mu_dm_full=mu_dm_full,
    std_dm_full=std_dm_full
)
print(f"Written Interaction Transformations NPZ → {npz_path}")

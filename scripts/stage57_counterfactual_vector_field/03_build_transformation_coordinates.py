"""
Stage 57 — Step 03: Build Continuous Mutation Transformation Coordinates.
Constructs a compact 17-dimensional continuous coordinate vector:
  - 9 Biochemical coordinates: [Δcharge, Δvolume, Δhydropathy, Δpolarity, Δaromaticity,
                                Δdonors, Δacceptors, ΔpI, ΔMW]
  - 8 Structural coordinates:  [Δpacking, Δcontact density, ΔH-bond, Δpolar contacts,
                                Δnonpolar contacts, Δelectrostatic, ΔvdW, ΔSASA]
All scaling and standardization are strictly performed inside training folds.
"""
import pandas as pd
import numpy as np
from pathlib import Path

OUT = Path("results/stage57")
OUT.mkdir(parents=True, exist_ok=True)

# ── 1. Load PDA Feature Tables ────────────────────────────────────────────────
df_pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_pda_bm = pd.read_parquet("results/stage42/pda_features_bench.parquet")
df_oof    = pd.read_csv(OUT / "stage57_oof_aligned.csv")

assert len(df_pda_tr) == 1180
assert len(df_pda_bm) == 976
assert len(df_oof) == 1180

CHEM_COORDS = [
    'delta_charge',
    'delta_volume',
    'delta_hydropathy',
    'delta_polarity',
    'delta_aromatic',
    'delta_donors',
    'delta_acceptors',
    'delta_pI',
    'delta_mw'
]

STRUCT_COORDS = [
    'delta_interface_contacts', # Δ packing
    'contact_density',          # contact density environment
    'delta_hb_sidechain',       # Δ H-bond environment
    'polar_contacts',           # polar contact environment
    'nonpolar_contacts',        # nonpolar contact environment
    'delta_elec_energy',        # Δ electrostatic environment
    'delta_vdw_energy',         # Δ vdW environment
    'delta_sasa'                # Δ SASA / interface exposure
]

ALL_COORDS = CHEM_COORDS + STRUCT_COORDS

# WT environment coordinates for environmental matching
WT_ENV_COORDS = [
    'wt_volume', 'wt_hydropathy', 'wt_polarity', 'wt_charge',
    'contacts_CC', 'contacts_CN', 'contacts_CO', 'contacts_NN', 'contacts_NO',
    'polar_contacts', 'nonpolar_contacts', 'contact_density', 'rsa_complex', 'wt_sasa'
]

# ── 2. Extract Raw Transformation Coordinates ─────────────────────────────────
Z_chem_tr   = df_pda_tr[CHEM_COORDS].values.astype(np.float32)
Z_struct_tr = df_pda_tr[STRUCT_COORDS].values.astype(np.float32)
Z_all_tr    = df_pda_tr[ALL_COORDS].values.astype(np.float32)
Env_tr      = df_pda_tr[WT_ENV_COORDS].values.astype(np.float32)

Z_chem_bm   = df_pda_bm[CHEM_COORDS].values.astype(np.float32)
Z_struct_bm = df_pda_bm[STRUCT_COORDS].values.astype(np.float32)
Z_all_bm    = df_pda_bm[ALL_COORDS].values.astype(np.float32)
Env_bm      = df_pda_bm[WT_ENV_COORDS].values.astype(np.float32)

# Check no NaNs
assert not np.isnan(Z_all_tr).any(), "NaN in Z_all_tr!"
assert not np.isnan(Z_all_bm).any(), "NaN in Z_all_bm!"
assert not np.isnan(Env_tr).any(), "NaN in Env_tr!"
assert not np.isnan(Env_bm).any(), "NaN in Env_bm!"

print("Continuous Transformation Coordinates Extracted:")
print(f"  Biochemical dimensions : {len(CHEM_COORDS)}")
print(f"  Structural dimensions  : {len(STRUCT_COORDS)}")
print(f"  Total transformation z : {len(ALL_COORDS)}")
print(f"  WT environment dims    : {len(WT_ENV_COORDS)}")
print(f"  Development samples    : {Z_all_tr.shape[0]}")
print(f"  Benchmark samples      : {Z_all_bm.shape[0]}")

# ── 3. Save Coordinates ───────────────────────────────────────────────────────
df_coords_dev = pd.DataFrame(Z_all_tr, columns=ALL_COORDS)
df_coords_dev.insert(0, "mutation_id", df_oof["mutation_id"])
df_coords_dev.insert(1, "complex_id", df_oof["complex_id"])
df_coords_dev.insert(2, "fold", df_oof["fold"])

csv_path = OUT / "stage57_transformation_coordinates.csv"
df_coords_dev.to_csv(csv_path, index=False)
print(f"Written dev coordinates CSV → {csv_path}")

npz_path = OUT / "stage57_transformation_coordinates.npz"
np.savez_compressed(
    npz_path,
    Z_all_tr=Z_all_tr,
    Z_chem_tr=Z_chem_tr,
    Z_struct_tr=Z_struct_tr,
    Env_tr=Env_tr,
    Z_all_bm=Z_all_bm,
    Z_chem_bm=Z_chem_bm,
    Z_struct_bm=Z_struct_bm,
    Env_bm=Env_bm,
    chem_coords=CHEM_COORDS,
    struct_coords=STRUCT_COORDS,
    all_coords=ALL_COORDS,
    wt_env_coords=WT_ENV_COORDS
)
print(f"Written coordinates NPZ → {npz_path}")

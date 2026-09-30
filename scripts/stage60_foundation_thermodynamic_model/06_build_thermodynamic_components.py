#!/usr/bin/env python3
"""
Step 06: Build Latent Thermodynamic Component Factorization Features
Extracts and standardizes 6 thermodynamic latent component groups:
1. Electrostatics (delta_elec_energy, delta_charge, polar_contacts)
2. vdW (delta_vdw_energy, contact_density, total_contacts)
3. H-bond (delta_hb_sidechain, hb_lost, hb_gained, is_hb_disrupted)
4. Packing (delta_interface_contacts, delta_severe_clashes, rsa_complex)
5. Solvation (delta_sasa, delta_asa_binding, delta_hydropathy)
6. Conformational (delta_cf_helix, delta_cf_sheet, unfolding_proxy)
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_te = pd.read_parquet("results/stage42/pda_features_bench.parquet")

thermo_groups = {
    "elec": ["delta_elec_energy", "delta_charge", "polar_contacts"],
    "vdw": ["delta_vdw_energy", "contact_density", "total_contacts"],
    "hb": ["delta_hb_sidechain", "hb_lost", "hb_gained", "is_hb_disrupted"],
    "pack": ["delta_interface_contacts", "delta_severe_clashes", "rsa_complex"],
    "solv": ["delta_sasa", "delta_asa_binding", "delta_hydropathy"],
    "conf": ["delta_cf_helix", "delta_cf_sheet", "unfolding_proxy"]
}

all_thermo_cols = []
for g, cols in thermo_groups.items():
    all_thermo_cols.extend(cols)

print(f"Total thermodynamic component features: {len(all_thermo_cols)} across {len(thermo_groups)} factors")

# Standardize train and bench
scaler = StandardScaler()
X_tr = scaler.fit_transform(df_tr[all_thermo_cols].values)
X_te = scaler.transform(df_te[all_thermo_cols].values)

# Build summary component score per factor (mean of standardized physical proxies)
col_idx = 0
comp_df_tr = pd.DataFrame()
comp_df_te = pd.DataFrame()

for g, cols in thermo_groups.items():
    n_c = len(cols)
    tr_sub = X_tr[:, col_idx:col_idx + n_c]
    te_sub = X_te[:, col_idx:col_idx + n_c]
    comp_df_tr[f"thermo_{g}"] = tr_sub.mean(axis=1)
    comp_df_te[f"thermo_{g}"] = te_sub.mean(axis=1)
    col_idx += n_c

comp_df_tr.to_csv("results/stage60/stage60_thermodynamic_components.csv", index=False)

np.savez_compressed(
    "results/stage60/stage60_thermodynamic_components.npz",
    X_tr_full=X_tr,
    X_te_full=X_te,
    X_tr_factors=comp_df_tr.values,
    X_te_factors=comp_df_te.values,
    feature_names=np.array(all_thermo_cols),
    factor_names=np.array(list(thermo_groups.keys()))
)

print(f"Saved stage60_thermodynamic_components.csv (N={len(comp_df_tr)})")
print(f"Saved stage60_thermodynamic_components.npz (Train={X_tr.shape}, Bench={X_te.shape})")

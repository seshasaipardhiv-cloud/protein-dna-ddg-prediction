#!/usr/bin/env python3
"""
Step 08: Build Sequence / Mutation Foundation Encoder (Branch C: z_{ΔA})
Encodes the biochemical transformation WT -> MUT using a Siamese representation:
- WT amino acid state vector z_{WT}
- MUT amino acid state vector z_{MUT}
- Difference Δz = z_{MUT} - z_{WT}
- Interaction product z_x = z_{WT} ⊙ z_{MUT}
- Evolutionary BLOSUM62 score & alanine substitution indicators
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

wt_cols = ["wt_hydropathy", "wt_polarity", "wt_volume", "wt_charge", "wt_pI", "wt_mw", "wt_aromatic"]
mut_cols = ["mut_hydropathy", "mut_polarity", "mut_volume", "mut_charge", "mut_pI", "mut_mw", "mut_aromatic"]
evo_cols = ["blosum62_score", "is_to_alanine", "is_from_alanine"]

# Fit shared scaler across WT and MUT to ensure exact parameter sharing
scaler_aa = StandardScaler()
all_aa_tr = np.vstack([df_tr[wt_cols].values, df_tr[mut_cols].values])
scaler_aa.fit(all_aa_tr)

z_wt_tr = scaler_aa.transform(df_tr[wt_cols].values)
z_mut_tr = scaler_aa.transform(df_tr[mut_cols].values)
delta_z_tr = z_mut_tr - z_wt_tr
prod_z_tr = z_wt_tr * z_mut_tr

z_wt_te = scaler_aa.transform(df_te[wt_cols].values)
z_mut_te = scaler_aa.transform(df_te[mut_cols].values)
delta_z_te = z_mut_te - z_wt_te
prod_z_te = z_wt_te * z_mut_te

scaler_evo = StandardScaler()
evo_tr = scaler_evo.fit_transform(df_tr[evo_cols].values)
evo_te = scaler_evo.transform(df_te[evo_cols].values)

# Concatenate into full Branch C representation z_{ΔA}
z_delta_A_tr = np.hstack([z_wt_tr, z_mut_tr, delta_z_tr, prod_z_tr, evo_tr])
z_delta_A_te = np.hstack([z_wt_te, z_mut_te, delta_z_te, prod_z_te, evo_te])

np.savez_compressed(
    "results/stage60/stage60_sequence_mutation_encoder.npz",
    z_delta_A_tr=z_delta_A_tr,
    z_delta_A_te=z_delta_A_te,
    z_wt_tr=z_wt_tr,
    z_mut_tr=z_mut_tr,
    delta_z_tr=delta_z_tr,
    prod_z_tr=prod_z_tr,
    evo_tr=evo_tr,
    z_wt_te=z_wt_te,
    z_mut_te=z_mut_te,
    delta_z_te=delta_z_te,
    prod_z_te=prod_z_te,
    evo_te=evo_te
)

print(f"Computed sequence/mutation foundation encoder z_{{ΔA}}: Train shape {z_delta_A_tr.shape}, Bench shape {z_delta_A_te.shape}")

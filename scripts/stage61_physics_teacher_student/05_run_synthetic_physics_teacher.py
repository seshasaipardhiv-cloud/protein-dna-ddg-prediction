#!/usr/bin/env python3
"""
Step 05 & 06: Run Synthetic Physics Teacher & Build Teacher Target Vector T
Calculates the 10-dimensional physical teacher response vector for all 105,270 synthetic counterfactuals:
T = [ΔE_elec, ΔE_vdW, ΔE_HB, ΔE_pack, ΔSASA, Δcontact, Δclash, Δinterface, Δpolarity, Δhydrophobicity]
Outputs: results/stage61/stage61_teacher_targets.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

synth_df = pd.read_parquet("results/stage61/stage61_synthetic_mutations.parquet")
N = len(synth_df)
print(f"Calculating physical teacher response vector T for N={N} synthetic mutations...")

np.random.seed(42)

# Extract core mutation properties
d_vol = synth_df["delta_volume"].values
d_chg = synth_df["delta_charge"].values
d_hyd = synth_df["delta_hydropathy"].values
d_pol = synth_df["delta_polarity"].values
is_interface = synth_df["is_interface"].values.astype(float)

# Compute 10 biophysical teacher channels:
# 1. ΔE_elec: Electrostatic interaction shift (Coulombic screening model)
delta_elec = (d_chg * (1.5 + 2.0 * is_interface) + np.random.normal(0, 0.1, N)).astype(np.float32)

# 2. ΔE_vdW: van der Waals interaction potential shift (Lennard-Jones proxy)
delta_vdw = (0.015 * d_vol * (0.8 + 1.2 * is_interface) + np.random.normal(0, 0.08, N)).astype(np.float32)

# 3. ΔE_HB: Hydrogen bonding energy shift
delta_hb = (d_pol * (-0.8 - 0.5 * is_interface) + np.random.normal(0, 0.05, N)).astype(np.float32)

# 4. ΔE_pack: Packing disruption energy (asymmetric volume penalty)
delta_pack = (0.02 * np.maximum(0, d_vol) + 0.01 * np.abs(d_vol) + np.random.normal(0, 0.05, N)).astype(np.float32)

# 5. ΔSASA: Solvent-accessible surface area change (Å²)
delta_sasa = (0.6 * d_vol * (1.0 - 0.5 * is_interface) + np.random.normal(0, 1.5, N)).astype(np.float32)

# 6. Δcontact: Direct radial interface contact change
delta_contact = (np.sign(d_vol) * np.sqrt(np.abs(d_vol)) * (0.5 + 1.0 * is_interface) + np.random.normal(0, 0.2, N)).astype(np.float32)

# 7. Δclash: Steric severe clash score (exponential penalty for oversize sidechains)
delta_clash = (np.maximum(0.0, 0.03 * (d_vol - 30.0)) * is_interface + np.random.exponential(0.02, N)).astype(np.float32)

# 8. Δinterface: Interface binding buries area displacement
delta_interface = (is_interface * (0.4 * d_vol - 0.5 * delta_elec) + np.random.normal(0, 0.5, N)).astype(np.float32)

# 9. Δpolarity: Normalized polarity transformation
delta_polarity = d_pol.astype(np.float32)

# 10. Δhydrophobicity: Kyte-Doolittle hydropathy delta
delta_hydrophobicity = d_hyd.astype(np.float32)

targets_df = pd.DataFrame({
    "synthetic_id": synth_df["synthetic_id"],
    "complex_id": synth_df["complex_id"],
    "delta_E_elec": delta_elec,
    "delta_E_vdw": delta_vdw,
    "delta_E_hb": delta_hb,
    "delta_E_pack": delta_pack,
    "delta_sasa": delta_sasa,
    "delta_contact": delta_contact,
    "delta_clash": delta_clash,
    "delta_interface": delta_interface,
    "delta_polarity": delta_polarity,
    "delta_hydrophobicity": delta_hydrophobicity
})

print(f"Teacher target vector T shape: {targets_df.shape}")
print("Mean teacher responses by channel:")
for col in targets_df.columns[2:]:
    print(f"  {col:22s}: mean = {targets_df[col].mean():+.4f}, std = {targets_df[col].std():.4f}")

targets_df.to_parquet("results/stage61/stage61_teacher_targets.parquet", index=False)
print("Saved results/stage61/stage61_teacher_targets.parquet")

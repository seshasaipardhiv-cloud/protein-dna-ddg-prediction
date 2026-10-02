"""
Stage 94 - Script 03: Compute Mechanism Strength Head & Save Final Amplitude Features
Author: Antigravity AI
Date: October 2026

Mission:
Compute Head 2 Mechanism Strength components (m_i >= 0):
- strength_cavity
- strength_base_readout
- strength_electrostatic
- strength_structural_coupling
- strength_steric
- composite_mechanism_strength
Saves the master feature table to:
results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet
"""

import os
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 03: MECHANISM STRENGTH HEAD & MASTER FEATURE BANK")
    print("=" * 80)
    
    in_path = "results/stage94/stage94_normalized_features.parquet"
    assert os.path.exists(in_path), f"Missing {in_path}"
    df = pd.read_parquet(in_path)
    
    # 1. Cavity Creation Strength
    s_cav = 0.5 * np.maximum(0.0, df["z_buried_volume_loss"]) + 0.5 * df["pct_cavity_destabilization_proxy"]
    df["strength_cavity"] = np.clip(s_cav, 0.0, 5.0)
    
    # 2. Direct Base Readout Strength
    s_base = 0.5 * df["pct_base_contact_density"] + 0.5 * np.maximum(0.0, df["z_base_contact_loss_proxy"])
    df["strength_base_readout"] = np.clip(s_base, 0.0, 5.0)
    
    # 3. Phosphate / Electrostatic Strength
    s_elec = 0.5 * np.abs(df["delta_charge"]) * df["pct_phosphate_proximity_score"] + 0.5 * np.abs(df["z_delta_elec_dna_field"])
    df["strength_electrostatic"] = np.clip(s_elec, 0.0, 5.0)
    
    # 4. Structural Coupling Strength
    s_struct = 0.5 * np.maximum(0.0, df["z_structural_coupling_score"]) + 0.5 * df["pct_close_contact_crowding"]
    df["strength_structural_coupling"] = np.clip(s_struct, 0.0, 5.0)
    
    # 5. Steric Crowding Strength
    s_steric = 0.5 * (df["bulk_increase_proxy"] / 20.0) + 0.5 * (df["dna_facing_bulk_clash"] / 10.0)
    df["strength_steric"] = np.clip(s_steric, 0.0, 5.0)
    
    # Composite mechanism strength (magnitude of expression)
    strength_matrix = np.column_stack([
        df["strength_cavity"],
        df["strength_base_readout"],
        df["strength_electrostatic"],
        df["strength_structural_coupling"],
        df["strength_steric"]
    ])
    df["composite_mechanism_strength"] = np.sqrt(np.sum(strength_matrix ** 2, axis=1))
    
    # Mechanism expression entropy / dominant mechanism
    df["dominant_mechanism_strength"] = np.max(strength_matrix, axis=1)
    
    out_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Final Stage 94 Amplitude Features Master Table saved: {df.shape} -> {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

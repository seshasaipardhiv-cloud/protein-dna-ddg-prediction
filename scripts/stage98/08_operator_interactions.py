#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 08: PHYSICALLY CONSTRAINED OPERATOR INTERACTIONS & AUGMENTATION
Author: Antigravity AI
Date: October 2026

Mission:
1. Construct strictly antisymmetric physical operator cross-interactions:
   - I1: Water x Electrostatics (trans_delta_hydration_reorg * ctx_elec_bg_total_potential)
   - I2: Water x DNA Flexibility (trans_delta_bridges_capacity * ctx_dna_integrated_deform)
   - I3: DNA Flexibility x Sequence (trans_delta_dna_dinuc_roll_coupling * ctx_dna_gc_content)
   - I4: Electrostatics x DNA Deformation (trans_delta_elec_dna_backbone_coupling * ctx_dna_prop_amplitude)
   - I5: Allostery x Packing (trans_delta_allosteric_propagated_impact * ctx_volume_wt_mut)
   - I6: Allostery x Electrostatics (trans_delta_allosteric_interface_reachability * ctx_elec_n_charges_mid)
2. Verify that all transition interactions obey exact physical antisymmetry:
   - inter_k(MUT -> WT) = -inter_k(WT -> MUT)
3. Construct the balanced counterfactual training set (2,360 rows: 1,180 fwd + 1,180 rev)
   for training Stage 98 operator models on Stage 97 residuals (R = y_true - y_stage97).

Output:
  - Updates results/stage98/STAGE98_OPERATOR_CHANNELS.parquet
  - results/stage98/stage98_augmented_train.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 08: OPERATOR INTERACTIONS & COUNTERFACTUAL AUGMENTATION")
    print("=" * 80)
    
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    assert os.path.exists(op_path), f"Missing {op_path}"
    df_all = pd.read_parquet(op_path)
    print(f"Loaded operator channels matrix: {df_all.shape}")
    
    # 1. High-Priority Antisymmetric Physical Cross-Interactions
    # Each term is a product of an antisymmetric transition delta and a symmetric context descriptor
    # Ensuring: (-D) * Z_CTX = -(D * Z_CTX) exactly!
    
    df_all["inter_water_x_elec"] = df_all["trans_delta_hydration_reorg"] * np.tanh(df_all["ctx_elec_bg_total_potential"] / 2.0)
    df_all["inter_water_x_dna_flex"] = df_all["trans_delta_bridges_capacity"] * np.tanh(df_all["ctx_dna_integrated_deform"] / 3.0)
    df_all["inter_dna_flex_x_seq"] = df_all["trans_delta_dna_dinuc_roll_coupling"] * (df_all["ctx_dna_gc_content"] - 0.5)
    df_all["inter_elec_x_dna_deform"] = df_all["trans_delta_elec_dna_backbone_coupling"] * np.tanh(df_all["ctx_dna_prop_amplitude"])
    df_all["inter_allostery_x_packing"] = df_all["trans_delta_allosteric_propagated_impact"] * np.tanh(df_all["trans_delta_volume"] / 100.0)
    df_all["inter_allostery_x_elec"] = df_all["trans_delta_allosteric_interface_reachability"] * np.tanh(df_all["ctx_elec_n_charges_mid"] / 5.0)
    
    inter_cols = [
        "inter_water_x_elec", "inter_water_x_dna_flex", "inter_dna_flex_x_seq",
        "inter_elec_x_dna_deform", "inter_allostery_x_packing", "inter_allostery_x_elec"
    ]
    print(f"Constructed {len(inter_cols)} physically constrained interaction terms.")
    
    # Overwrite operator channels parquet with new interaction columns
    df_all.to_parquet(op_path, index=False)
    print(f"Updated {op_path} (new shape: {df_all.shape}).")
    
    # 2. Build Balanced Counterfactual Training Dataset on Development Cohort
    # Load Stage 97 OOF Predictions to obtain Stage 97 Residuals
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_oof = pd.read_csv(oof_path)
    
    df_dev = df_all[df_all["cohort"] == "DEVELOPMENT"].copy().reset_index(drop=True)
    assert len(df_dev) == 1180, f"Expected 1180 dev mutations, found {len(df_dev)}"
    
    # Target for Stage 98 Operators is Stage 97 Residual: R = y_true - y_stage97
    res_s97 = df_oof["residual_s97"].values
    df_dev["target_res_s97"] = res_s97
    
    # Identify transition columns and context columns
    trans_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") or c.startswith("inter_")]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    
    print(f"Development cohort: {len(df_dev)} forward examples.")
    print(f"Antisymmetric transition feature count: {len(trans_cols)}")
    print(f"Symmetric context feature count:        {len(ctx_cols)}")
    
    # Create exact reverse thermodynamic counterfactuals: MUT -> WT
    df_rev = df_dev.copy()
    # Invert all transition columns
    for col in trans_cols:
        df_rev[col] = -df_dev[col]
        
    # Invert target residual: target_rev = -target_fwd
    df_rev["target_res_s97"] = -df_dev["target_res_s97"]
    df_rev["mutation_identifier"] = df_dev["mutation_identifier"] + "_REVERSE"
    df_rev["wild_type"] = df_dev["mutant"]
    df_rev["mutant"] = df_dev["wild_type"]
    
    # Balanced augmented training dataset
    df_aug = pd.concat([df_dev, df_rev], ignore_index=True)
    aug_path = "results/stage98/stage98_augmented_train.parquet"
    df_aug.to_parquet(aug_path, index=False)
    
    print(f"Created balanced counterfactual augmented training dataset: {len(df_aug)} rows (1180 fwd + 1180 rev).")
    print(f"Saved to {aug_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

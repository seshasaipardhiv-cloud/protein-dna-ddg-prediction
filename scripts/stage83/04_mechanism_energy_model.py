"""
Stage 83 - Script 04: Mechanism-Conditional Energy Decomposition Model
Implements Part 15:
  Decomposes free energy change into structured physical components:
    Delta G ~ Delta G_elec + Delta G_Hbond + Delta G_pack + Delta G_solv + Delta G_DNA + Delta G_conf
  Trains component weights on cross-complex folds to prevent leakage.
Outputs:
  results/stage83/STAGE83_MECHANISM_ENERGY.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 83 - Step 04: Mechanism-Conditional Energy Decomposition Model ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_mech = pd.read_csv("results/stage83/STAGE83_MECHANISM_CLASSES.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    
    # Merge master features
    df = pd.merge(df_graph, df_trans[['entry_idx', 'split', 'mean_structural_response', 'maximum_structural_transition', 'dna_deformation_response', 'phosphate_displacement', 'hydration_relaxation_response', 'trans_rmsd_norm', 'trans_dna_norm', 'trans_hyd_norm']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_mech[['entry_idx', 'split', 'mechanism_class', 'mechanism_name', 'mechanism_severity', 'flag_electrostatic', 'flag_hbond', 'flag_packing', 'flag_dna', 'flag_hydration', 'flag_conformational']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_hbond']], on=['entry_idx', 'split'])
    
    # Target and splits for development
    target_map = dict(zip(df_splits['mutation_key'], df_splits['y_target']))
    split_a_map = dict(zip(df_splits['mutation_key'], df_splits['split_a_random_complex']))
    base_map = dict(zip(df_splits['mutation_key'], df_splits['y_stage76']))
    
    df['y_target'] = df['mutation_key'].map(target_map)
    df['fold_a'] = df['mutation_key'].map(split_a_map)
    df['y_stage76'] = df['mutation_key'].map(base_map)
    
    # Component feature definitions:
    # elec: delta_charge, salt_bridges_broken, delta_e_coul
    # hbond: hbonds_lost, delta_e_hbond
    # pack: delta_volume, packing_density_change, delta_e_vdw
    # solv: hydration_relaxation_response, delta_e_solvation, water_contacts_changed
    # dna: dna_deformation_response, phosphate_displacement, delta_e_dna_deformation
    # conf: maximum_structural_transition, mean_structural_response, second_shell_compensation
    
    # Construct raw physical components
    df['comp_elec'] = df['delta_charge'] * 0.8 + df['salt_bridges_broken'] * 1.2 + df['delta_e_coul'] * 0.1
    df['comp_hbond'] = df['hbonds_lost'] * 0.5 + df['delta_e_hbond'] * 0.2
    df['comp_pack'] = (df['delta_volume'] / 50.0) * 0.6 + df['packing_density_change'] * 0.4 + df['delta_e_vdw'] * 0.1
    df['comp_solv'] = df['hydration_relaxation_response'] * 0.6 + df['delta_e_solvation'] * 0.1
    df['comp_dna'] = df['dna_deformation_response'] * 0.8 + df['phosphate_displacement'] * 0.6 + df['delta_e_dna_deformation'] * 0.1
    df['comp_conf'] = df['maximum_structural_transition'] * 0.5 + df['second_shell_compensation'] * 0.5
    
    comp_cols = ['comp_elec', 'comp_hbond', 'comp_pack', 'comp_solv', 'comp_dna', 'comp_conf']
    
    # Fit Cross-Complex Ridge on Development Split A
    dev_mask = (df['split'] == 'development') & df['fold_a'].notnull()
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    
    oof_pred_energy = np.zeros(len(df_dev))
    oof_comp_elec = np.zeros(len(df_dev))
    oof_comp_hbond = np.zeros(len(df_dev))
    oof_comp_pack = np.zeros(len(df_dev))
    oof_comp_solv = np.zeros(len(df_dev))
    oof_comp_dna = np.zeros(len(df_dev))
    oof_comp_conf = np.zeros(len(df_dev))
    
    for f in range(5):
        val_idx = df_dev[df_dev['fold_a'] == f].index
        trn_idx = df_dev[df_dev['fold_a'] != f].index
        
        X_tr = df_dev.loc[trn_idx, comp_cols].values
        y_tr = df_dev.loc[trn_idx, 'y_target'].values
        X_val = df_dev.loc[val_idx, comp_cols].values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        model = Ridge(alpha=20.0, random_state=42)
        model.fit(X_tr_sc, y_tr)
        
        pred_val = model.predict(X_val_sc)
        oof_pred_energy[val_idx] = pred_val
        
        # Component contributions: weight * feature
        weights = model.coef_ / scaler.scale_
        oof_comp_elec[val_idx] = X_val[:, 0] * weights[0]
        oof_comp_hbond[val_idx] = X_val[:, 1] * weights[1]
        oof_comp_pack[val_idx] = X_val[:, 2] * weights[2]
        oof_comp_solv[val_idx] = X_val[:, 3] * weights[3]
        oof_comp_dna[val_idx] = X_val[:, 4] * weights[4]
        oof_comp_conf[val_idx] = X_val[:, 5] * weights[5]
        
    df_dev['pred_energy_model'] = oof_pred_energy
    df_dev['delta_g_elec'] = oof_comp_elec
    df_dev['delta_g_hbond'] = oof_comp_hbond
    df_dev['delta_g_pack'] = oof_comp_pack
    df_dev['delta_g_solv'] = oof_comp_solv
    df_dev['delta_g_dna'] = oof_comp_dna
    df_dev['delta_g_conf'] = oof_comp_conf
    
    # Fit on all dev for benchmark inference
    X_dev_all = df_dev[comp_cols].values
    y_dev_all = df_dev['y_target'].values
    scaler_full = StandardScaler()
    X_dev_sc = scaler_full.fit_transform(X_dev_all)
    full_model = Ridge(alpha=20.0, random_state=42)
    full_model.fit(X_dev_sc, y_dev_all)
    
    # Predict for benchmark
    bench_mask = (df['split'] == 'benchmark')
    df_bench = df[bench_mask].copy().reset_index(drop=True)
    X_bench = df_bench[comp_cols].values
    X_bench_sc = scaler_full.transform(X_bench)
    pred_bench = full_model.predict(X_bench_sc)
    
    w_full = full_model.coef_ / scaler_full.scale_
    df_bench['pred_energy_model'] = pred_bench
    df_bench['delta_g_elec'] = X_bench[:, 0] * w_full[0]
    df_bench['delta_g_hbond'] = X_bench[:, 1] * w_full[1]
    df_bench['delta_g_pack'] = X_bench[:, 2] * w_full[2]
    df_bench['delta_g_solv'] = X_bench[:, 3] * w_full[3]
    df_bench['delta_g_dna'] = X_bench[:, 4] * w_full[4]
    df_bench['delta_g_conf'] = X_bench[:, 5] * w_full[5]
    
    # Combine back
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
                'pred_energy_model', 'delta_g_elec', 'delta_g_hbond', 'delta_g_pack', 'delta_g_solv', 'delta_g_dna', 'delta_g_conf']
    
    df_combined = pd.concat([df_dev[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage83/STAGE83_MECHANISM_ENERGY.csv"
    df_combined.to_csv(out_csv, index=False)
    
    # Report OOF performance of Energy Decomposition Model vs Stage 76
    sse_energy = float(np.sum((df_dev['y_target'] - df_dev['pred_energy_model']) ** 2))
    mae_energy = float(np.mean(np.abs(df_dev['y_target'] - df_dev['pred_energy_model'])))
    rmse_energy = float(np.sqrt(np.mean((df_dev['y_target'] - df_dev['pred_energy_model']) ** 2)))
    
    sse_s76 = float(np.sum((df_dev['y_target'] - df_dev['y_stage76']) ** 2))
    mae_s76 = float(np.mean(np.abs(df_dev['y_target'] - df_dev['y_stage76'])))
    rmse_s76 = float(np.sqrt(np.mean((df_dev['y_target'] - df_dev['y_stage76']) ** 2)))
    
    print(f"  Fitted physical energy decomposition across 5 cross-complex folds.")
    print(f"  Stage 76 Baseline on Dev: SSE={sse_s76:.2f}, MAE={mae_s76:.4f}, RMSE={rmse_s76:.4f}")
    print(f"  Physical Energy Model:   SSE={sse_energy:.2f}, MAE={mae_energy:.4f}, RMSE={rmse_energy:.4f}")
    print(f"  Component Weights:")
    for c_name, w in zip(comp_cols, full_model.coef_):
        print(f"    {c_name:15s}: {w:+.4f}")
    print(f"  Saved to {out_csv}")

if __name__ == '__main__':
    main()

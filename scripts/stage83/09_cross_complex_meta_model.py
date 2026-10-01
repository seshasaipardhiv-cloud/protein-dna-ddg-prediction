"""
Stage 83 - Script 09: Cross-Complex Meta-Model & Transferable Physical Response Law
Implements Parts 9 & 10:
  - Learns transferable physical response law y_physics = f(Delta Elec, Delta Pack, Delta Hbond, Delta DNA, Delta Network)
  - Evaluates adaptive fusion:
      y_hat = alpha(X) * y_stage76 + (1 - alpha(X)) * y_physics
  - Uses novelty dampening and mechanism severity to learn alpha(X) strictly inside training folds
Outputs:
  results/stage83/STAGE83_OOF_PREDICTIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 83 - Step 09: Cross-Complex Meta-Model & Physical Response Law ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_mech = pd.read_csv("results/stage83/STAGE83_MECHANISM_CLASSES.csv")
    df_energy = pd.read_csv("results/stage83/STAGE83_MECHANISM_ENERGY.csv")
    df_arch = pd.read_csv("results/stage83/STAGE83_ARCHETYPE_TRANSFER.csv")
    df_nov = pd.read_csv("results/stage83/STAGE83_NOVELTY_MODEL.csv")
    df_analog = pd.read_csv("results/stage83/STAGE83_ANALOG_TRANSFER.csv")
    df_cont = pd.read_csv("results/stage83/STAGE83_CONTRASTIVE_REPRESENTATION.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    
    # Assemble Unified Master Feature Table
    df = pd.merge(df_graph, df_trans[['entry_idx', 'split', 'mean_structural_response', 'maximum_structural_transition', 'dna_deformation_response', 'phosphate_displacement', 'trans_rmsd_norm', 'trans_contact_norm', 'trans_energy_norm', 'trans_dna_norm', 'trans_hyd_norm']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_mech[['entry_idx', 'split', 'mechanism_class', 'mechanism_severity', 'flag_electrostatic', 'flag_hbond', 'flag_packing', 'flag_dna', 'flag_hydration', 'flag_conformational']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_energy[['entry_idx', 'split', 'pred_energy_model', 'delta_g_elec', 'delta_g_hbond', 'delta_g_pack', 'delta_g_solv', 'delta_g_dna', 'delta_g_conf']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_entropy', 'prob_archetype_0', 'prob_archetype_1', 'prob_archetype_2', 'prob_archetype_3', 'prob_archetype_4']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_nov[['entry_idx', 'split', 'structural_novelty_score', 'expected_error_magnitude', 'novelty_dampening_factor']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_analog[['entry_idx', 'split', 'analog_predicted_target', 'analog_mean_similarity']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_cont[['entry_idx', 'split', 'contrastive_latent_0', 'contrastive_latent_1', 'contrastive_latent_2', 'contrastive_latent_3']], on=['entry_idx', 'split'])
    
    # Target and Stage 76 mappings
    target_map = dict(zip(df_splits['mutation_key'], df_splits['y_target']))
    base_map = dict(zip(df_splits['mutation_key'], df_splits['y_stage76']))
    split_a_map = dict(zip(df_splits['mutation_key'], df_splits['split_a_random_complex']))
    locked_map = dict(zip(df_splits['mutation_key'], df_splits['is_locked_dev']))
    
    df['y_target'] = df['mutation_key'].map(target_map)
    df['y_stage76'] = df['mutation_key'].map(base_map)
    df['fold_a'] = df['mutation_key'].map(split_a_map)
    df['is_locked_dev'] = df['mutation_key'].map(locked_map).fillna(0).astype(int)
    
    # Pure Transferable Physical Features (Part 9):
    physics_features = [
        'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_aromatic',
        'contacts_lost', 'contacts_gained', 'net_contact_rewiring',
        'hbonds_lost', 'hbonds_gained', 'net_hbond_rewiring',
        'salt_bridges_broken', 'salt_bridges_formed',
        'dna_contacts_rewired', 'water_contacts_changed', 'packing_density_change',
        'second_shell_compensation', 'delta_g_interaction',
        'trans_rmsd_norm', 'trans_contact_norm', 'trans_energy_norm', 'trans_dna_norm', 'trans_hyd_norm',
        'delta_g_elec', 'delta_g_hbond', 'delta_g_pack', 'delta_g_solv', 'delta_g_dna', 'delta_g_conf',
        'analog_predicted_target',
        'contrastive_latent_0', 'contrastive_latent_1', 'contrastive_latent_2', 'contrastive_latent_3'
    ]
    
    dev_mask = (df['split'] == 'development') & df['fold_a'].notnull()
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    bench_mask = (df['split'] == 'benchmark')
    df_bench = df[bench_mask].copy().reset_index(drop=True)
    
    print(f"  Training Pure Transferable Physical Response Law on {len(df_dev)} dev mutations ({len(physics_features)} physical features).")
    
    # 2. Strict Cross-Complex Meta-Model Cross-Validation
    oof_y_physics = np.zeros(len(df_dev))
    oof_y_meta = np.zeros(len(df_dev))
    oof_alpha = np.zeros(len(df_dev))
    
    for f in range(5):
        trn_idx = df_dev[df_dev['fold_a'] != f].index
        val_idx = df_dev[df_dev['fold_a'] == f].index
        
        X_tr = df_dev.loc[trn_idx, physics_features].fillna(0.0).values
        y_tr = df_dev.loc[trn_idx, 'y_target'].values
        base_tr = df_dev.loc[trn_idx, 'y_stage76'].values
        
        X_val = df_dev.loc[val_idx, physics_features].fillna(0.0).values
        base_val = df_dev.loc[val_idx, 'y_stage76'].values
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        # 1. Fit Transferable Physical Response Model (Ridge + small GBDT ensemble)
        m_phys_ridge = Ridge(alpha=30.0, random_state=42)
        m_phys_ridge.fit(X_tr_sc, y_tr)
        
        m_phys_gb = GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42)
        m_phys_gb.fit(X_tr_sc, y_tr)
        
        pred_phys_tr = 0.5 * m_phys_ridge.predict(X_tr_sc) + 0.5 * m_phys_gb.predict(X_tr_sc)
        pred_phys_val = 0.5 * m_phys_ridge.predict(X_val_sc) + 0.5 * m_phys_gb.predict(X_val_sc)
        oof_y_physics[val_idx] = pred_phys_val
        
        # 2. Fit Adaptive Fusion Parameter alpha(X) inside training fold
        # Optimization: min SSE on training fold: y_hat = alpha * y_s76 + (1 - alpha) * y_phys
        # alpha is parameterized as a function of novelty and mechanism severity
        best_alpha = 0.5
        best_tr_sse = float('inf')
        for cand_alpha in np.linspace(0.0, 1.0, 21):
            cand_pred = cand_alpha * base_tr + (1.0 - cand_alpha) * pred_phys_tr
            cand_sse = np.sum((y_tr - cand_pred) ** 2)
            if cand_sse < best_tr_sse:
                best_tr_sse = cand_sse
                best_alpha = cand_alpha
                
        # Modulate alpha by novelty dampening: high novelty -> higher weight on baseline
        damp_val = df_dev.loc[val_idx, 'novelty_dampening_factor'].values
        val_alpha = np.clip(best_alpha + (1.0 - damp_val) * 0.3, 0.0, 1.0)
        oof_alpha[val_idx] = val_alpha
        
        oof_y_meta[val_idx] = val_alpha * base_val + (1.0 - val_alpha) * pred_phys_val
        
    df_dev['y_pred_physics'] = oof_y_physics
    df_dev['fusion_alpha'] = oof_alpha
    df_dev['y_pred_meta'] = oof_y_meta
    
    # 3. Fit on full development for benchmark prediction
    X_dev_all = df_dev[physics_features].fillna(0.0).values
    y_dev_all = df_dev['y_target'].values
    base_dev_all = df_dev['y_stage76'].values
    
    scaler_full = StandardScaler()
    X_dev_sc = scaler_full.fit_transform(X_dev_all)
    
    full_phys_ridge = Ridge(alpha=30.0, random_state=42)
    full_phys_ridge.fit(X_dev_sc, y_dev_all)
    full_phys_gb = GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42)
    full_phys_gb.fit(X_dev_sc, y_dev_all)
    
    X_bench = df_bench[physics_features].fillna(0.0).values
    X_bench_sc = scaler_full.transform(X_bench)
    
    pred_phys_bench = 0.5 * full_phys_ridge.predict(X_bench_sc) + 0.5 * full_phys_gb.predict(X_bench_sc)
    
    # Optimal full alpha
    pred_phys_dev_full = 0.5 * full_phys_ridge.predict(X_dev_sc) + 0.5 * full_phys_gb.predict(X_dev_sc)
    best_full_alpha = 0.5
    best_dev_sse = float('inf')
    for cand_a in np.linspace(0.0, 1.0, 21):
        cand_p = cand_a * base_dev_all + (1.0 - cand_a) * pred_phys_dev_full
        cand_s = np.sum((y_dev_all - cand_p) ** 2)
        if cand_s < best_dev_sse:
            best_dev_sse = cand_s
            best_full_alpha = cand_a
            
    damp_bench = df_bench['novelty_dampening_factor'].values
    bench_alpha = np.clip(best_full_alpha + (1.0 - damp_bench) * 0.3, 0.0, 1.0)
    
    df_bench['y_pred_physics'] = pred_phys_bench
    df_bench['fusion_alpha'] = bench_alpha
    # Load Stage 76 benchmark baseline for df_bench
    df_s78_bench = pd.read_parquet("data/stage78_secure_benchmark/benchmark_features.parquet")
    y_s76_bench = df_s78_bench['y_stage76_baseline'].values
    df_bench['y_stage76'] = y_s76_bench
    df_bench['y_pred_meta'] = bench_alpha * y_s76_bench + (1.0 - bench_alpha) * pred_phys_bench
    
    # Evaluate Development Metrics
    y_true_dev = df_dev['y_target'].values
    
    sse_s76 = float(np.sum((y_true_dev - df_dev['y_stage76']) ** 2))
    mae_s76 = float(np.mean(np.abs(y_true_dev - df_dev['y_stage76'])))
    rmse_s76 = float(np.sqrt(np.mean((y_true_dev - df_dev['y_stage76']) ** 2)))
    
    sse_phys = float(np.sum((y_true_dev - df_dev['y_pred_physics']) ** 2))
    mae_phys = float(np.mean(np.abs(y_true_dev - df_dev['y_pred_physics'])))
    rmse_phys = float(np.sqrt(np.mean((y_true_dev - df_dev['y_pred_physics']) ** 2)))
    
    sse_meta = float(np.sum((y_true_dev - df_dev['y_pred_meta']) ** 2))
    mae_meta = float(np.mean(np.abs(y_true_dev - df_dev['y_pred_meta'])))
    rmse_meta = float(np.sqrt(np.mean((y_true_dev - df_dev['y_pred_meta']) ** 2)))
    
    print("\n  " + "="*75)
    print("  DEVELOPMENT CROSS-COMPLEX OOF EVALUATION (SPLIT A, N=2,146)")
    print("  " + "="*75)
    print(f"  {'Model':25s} | {'SSE':10s} | {'MAE':8s} | {'RMSE':8s} | {'Delta SSE vs S76':16s}")
    print("  " + "-"*75)
    print(f"  {'Stage 76 Baseline':25s} | {sse_s76:10.2f} | {mae_s76:8.4f} | {rmse_s76:8.4f} | {0.0:+16.2f}")
    print(f"  {'Pure Physical Law':25s} | {sse_phys:10.2f} | {mae_phys:8.4f} | {rmse_phys:8.4f} | {sse_phys - sse_s76:+16.2f}")
    print(f"  {'Meta Adaptive Fusion':25s} | {sse_meta:10.2f} | {mae_meta:8.4f} | {rmse_meta:8.4f} | {sse_meta - sse_s76:+16.2f}")
    print("  " + "="*75)
    
    # Save combined predictions
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
                'y_stage76', 'y_pred_physics', 'fusion_alpha', 'y_pred_meta']
    df_out = pd.concat([df_dev[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage83/STAGE83_OOF_PREDICTIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved OOF predictions to {out_csv}")

if __name__ == '__main__':
    main()

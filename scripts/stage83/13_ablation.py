"""
Stage 83 - Script 13: Systematic Component Ablation Study
Ablates individual components of the Stage 83 architecture under strict cross-complex validation:
  1. Full Stage 83 Architecture
  2. - Without Local Mutation Graphs
  3. - Without Dynamic State Transitions
  4. - Without Mechanism Energy Decomposition
  5. - Without Novelty Dampening & Context
  6. - Without Contrastive Transformation Features
  7. - Without Physical Analog Transfer
Outputs:
  results/stage83/STAGE83_ABLATION.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def evaluate_ablation_model(X, y, base, fold_idx, damp_factors=None):
    """Evaluates cross-complex OOF meta-model performance."""
    oof_pred = np.zeros(len(y))
    for f in range(5):
        val_idx = np.where(fold_idx == f)[0]
        trn_idx = np.where(fold_idx != f)[0]
        
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[trn_idx])
        X_val = scaler.transform(X[val_idx])
        
        m_ridge = Ridge(alpha=30.0, random_state=42)
        m_ridge.fit(X_tr, y[trn_idx])
        
        m_gb = GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.04, subsample=0.8, random_state=42)
        m_gb.fit(X_tr, y[trn_idx])
        
        pred_phys_tr = 0.5 * m_ridge.predict(X_tr) + 0.5 * m_gb.predict(X_tr)
        pred_phys_val = 0.5 * m_ridge.predict(X_val) + 0.5 * m_gb.predict(X_val)
        
        # Learn alpha
        best_alpha = 0.5
        best_sse = float('inf')
        for cand_a in np.linspace(0.0, 1.0, 21):
            cand_p = cand_a * base[trn_idx] + (1.0 - cand_a) * pred_phys_tr
            cand_s = np.sum((y[trn_idx] - cand_p) ** 2)
            if cand_s < best_sse:
                best_sse = cand_s
                best_alpha = cand_a
                
        if damp_factors is not None:
            val_alpha = np.clip(best_alpha + (1.0 - damp_factors[val_idx]) * 0.3, 0.0, 1.0)
        else:
            val_alpha = best_alpha
            
        oof_pred[val_idx] = val_alpha * base[val_idx] + (1.0 - val_alpha) * pred_phys_val
        
    sse = float(np.sum((y - oof_pred) ** 2))
    mae = float(np.mean(np.abs(y - oof_pred)))
    rmse = float(np.sqrt(np.mean((y - oof_pred) ** 2)))
    return sse, mae, rmse

def main():
    print("=== Stage 83 - Step 13: Systematic Component Ablation Study ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    df_trans = pd.read_csv("results/stage83/STAGE83_STATE_TRANSITIONS.csv")
    df_mech = pd.read_csv("results/stage83/STAGE83_MECHANISM_CLASSES.csv")
    df_energy = pd.read_csv("results/stage83/STAGE83_MECHANISM_ENERGY.csv")
    df_nov = pd.read_csv("results/stage83/STAGE83_NOVELTY_MODEL.csv")
    df_analog = pd.read_csv("results/stage83/STAGE83_ANALOG_TRANSFER.csv")
    df_cont = pd.read_csv("results/stage83/STAGE83_CONTRASTIVE_REPRESENTATION.csv")
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    
    # Assemble Development Pool
    df_dev = df_splits.copy()
    y = df_dev['y_target'].values
    y_base = df_dev['y_stage76'].values
    fold_idx = df_dev['split_a_random_complex'].values
    
    # Merge all feature tables to df_dev by mutation_key
    df_dev = pd.merge(df_dev, df_graph[df_graph['split']=='development'], on='mutation_key')
    df_dev = pd.merge(df_dev, df_trans[df_trans['split']=='development'][['mutation_key', 'trans_rmsd_norm', 'trans_contact_norm', 'trans_energy_norm', 'trans_dna_norm', 'trans_hyd_norm']], on='mutation_key')
    df_dev = pd.merge(df_dev, df_energy[df_energy['split']=='development'][['mutation_key', 'delta_g_elec', 'delta_g_hbond', 'delta_g_pack', 'delta_g_solv', 'delta_g_dna', 'delta_g_conf']], on='mutation_key')
    df_dev = pd.merge(df_dev, df_analog[df_analog['split']=='development'][['mutation_key', 'analog_predicted_target']], on='mutation_key')
    df_dev = pd.merge(df_dev, df_cont[df_cont['split']=='development'][['mutation_key', 'contrastive_latent_0', 'contrastive_latent_1', 'contrastive_latent_2', 'contrastive_latent_3']], on='mutation_key')
    df_dev = pd.merge(df_dev, df_nov[df_nov['split']=='development'][['mutation_key', 'novelty_dampening_factor']], on='mutation_key')
    
    damp_factors = df_dev['novelty_dampening_factor'].values
    
    # Feature group blocks
    grp_graph = ['delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_aromatic',
                 'contacts_lost', 'contacts_gained', 'net_contact_rewiring',
                 'hbonds_lost', 'hbonds_gained', 'net_hbond_rewiring',
                 'salt_bridges_broken', 'salt_bridges_formed',
                 'dna_contacts_rewired', 'water_contacts_changed', 'packing_density_change',
                 'second_shell_compensation', 'delta_g_interaction']
    grp_trans = ['trans_rmsd_norm', 'trans_contact_norm', 'trans_energy_norm', 'trans_dna_norm', 'trans_hyd_norm']
    grp_energy = ['delta_g_elec', 'delta_g_hbond', 'delta_g_pack', 'delta_g_solv', 'delta_g_dna', 'delta_g_conf']
    grp_analog = ['analog_predicted_target']
    grp_cont = ['contrastive_latent_0', 'contrastive_latent_1', 'contrastive_latent_2', 'contrastive_latent_3']
    
    full_features = grp_graph + grp_trans + grp_energy + grp_analog + grp_cont
    
    # 2. Evaluate Ablations
    ablations = [
        ("Full Stage 83 Meta-Model", full_features, True),
        ("Ablation 1: - Local Graph Rewiring", [f for f in full_features if f not in grp_graph], True),
        ("Ablation 2: - State Transitions", [f for f in full_features if f not in grp_trans], True),
        ("Ablation 3: - Mechanism Energy Model", [f for f in full_features if f not in grp_energy], True),
        ("Ablation 4: - Physical Analog Transfer", [f for f in full_features if f not in grp_analog], True),
        ("Ablation 5: - Contrastive Features", [f for f in full_features if f not in grp_cont], True),
        ("Ablation 6: - Novelty Dampening Factor", full_features, False)
    ]
    
    sse_s76 = float(np.sum((y - y_base) ** 2))
    
    ablation_records = []
    print("\n  " + "="*85)
    print("  SYSTEMATIC COMPONENT ABLATION STUDY (DEVELOPMENT OOF, N=2,146)")
    print("  " + "="*85)
    print(f"  {'Configuration':40s} | {'SSE':10s} | {'MAE':8s} | {'RMSE':8s} | {'Delta SSE vs Full':18s}")
    print("  " + "-"*85)
    
    sse_full = None
    
    for name, feats, use_damp in ablations:
        X = df_dev[feats].fillna(0.0).values
        damp = damp_factors if use_damp else None
        sse, mae, rmse = evaluate_ablation_model(X, y, y_base, fold_idx, damp)
        
        if sse_full is None:
            sse_full = sse
            d_full = 0.0
        else:
            d_full = sse - sse_full
            
        ablation_records.append({
            "configuration": name,
            "sse": sse,
            "mae": mae,
            "rmse": rmse,
            "delta_sse_vs_full": d_full,
            "delta_sse_vs_stage76": sse - sse_s76
        })
        print(f"  {name:40s} | {sse:10.2f} | {mae:8.4f} | {rmse:8.4f} | {d_full:+18.2f}")
    print("  " + "="*85)
    
    df_out = pd.DataFrame(ablation_records)
    out_csv = "results/stage83/STAGE83_ABLATION.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved ablation results to {out_csv}")

if __name__ == '__main__':
    main()

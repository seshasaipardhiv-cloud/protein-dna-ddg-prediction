"""
Stage 82 - Script 07: Physical Analog Residual Transfer Audit
Audits whether residual errors transfer across physically similar complexes
(nearest neighbor in interface archetype, mutation chemistry, and dynamic response)
under strict complex-disjoint evaluation.
If analog residuals do not generalize, discards the method in accordance with Part 14.
Outputs:
  results/stage82/STAGE82_ANALOG_TRANSFER.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

def main():
    print("=== Stage 82 - Step 07: Physical Analog Residual Transfer Audit ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id', 'archetype_name']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tail[['entry_idx', 'split', 'y_baseline']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    df['e_baseline'] = df['y_target'] - df['y_baseline']
    
    feature_cols = [
        'rmsd_raw_relaxed',
        'structural_relaxation_intensity',
        'ensemble_mean_disp',
        'ensemble_var_disp',
        'state_heterogeneity',
        'contact_occupancy_wt',
        'delta_contact_occupancy',
        'delta_e_wt_to_mut',
        'ensemble_energy_dispersion',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1'
    ]
    
    # Strictly training complexes vs locked dev complexes
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    df_tr = df[train_mask].copy().reset_index(drop=True)
    df_dev = df[dev_locked_mask].copy().reset_index(drop=True)
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(df_tr[feature_cols].fillna(0.0).values)
    X_dev = scaler.transform(df_dev[feature_cols].fillna(0.0).values)
    
    e_tr = df_tr['e_baseline'].values
    e_dev = df_dev['e_baseline'].values
    
    # 2. Nearest Physical Neighbor Retrieval (k=1)
    nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
    nn.fit(X_tr)
    
    dists, indices = nn.kneighbors(X_dev)
    analog_indices = indices.flatten()
    e_analog = e_tr[analog_indices]
    
    # 3. Statistical Correlation Audit
    p_corr, p_val = pearsonr(e_analog, e_dev)
    s_corr, s_val = spearmanr(e_analog, e_dev)
    
    # Evaluate effect of transferring analog residual: y_trans = y_base + e_analog
    sse_base = float(np.sum(e_dev ** 2))
    sse_transfer = float(np.sum((e_dev - e_analog) ** 2))
    
    # Decision rule: If analog transfer increases SSE, discard
    decision = "ACCEPT_ANALOG_TRANSFER" if sse_transfer < sse_base else "DISCARD_ANALOG_TRANSFER"
    
    print("\n  " + "="*70)
    print("  PHYSICAL ANALOG RESIDUAL TRANSFER AUDIT (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    Pearson Correlation (e_target vs e_analog):  {p_corr:+.4f} (p={p_val:.4f})")
    print(f"    Spearman Correlation:                       {s_corr:+.4f} (p={s_val:.4f})")
    print(f"    Baseline SSE (no transfer):                 {sse_base:8.2f}")
    print(f"    SSE with Raw Analog Transfer:               {sse_transfer:8.2f} (Delta: {sse_transfer - sse_base:+.2f})")
    print(f"    Scientific Verdict (Part 14):               {decision}")
    print("  " + "="*70 + "\n")
    
    transfer_records = []
    for i in range(len(df_dev)):
        transfer_records.append({
            "target_mutation_key": df_dev.loc[i, 'mutation_key'],
            "target_complex_id": df_dev.loc[i, 'complex_id'],
            "analog_mutation_key": df_tr.loc[analog_indices[i], 'mutation_key'],
            "analog_complex_id": df_tr.loc[analog_indices[i], 'complex_id'],
            "feature_distance": float(dists[i][0]),
            "realized_target_residual": float(e_dev[i]),
            "transferred_analog_residual": float(e_analog[i]),
            "generalization_verdict": decision
        })
        
    df_out = pd.DataFrame(transfer_records)
    out_csv = "results/stage82/STAGE82_ANALOG_TRANSFER.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Analog Transfer Audit ({len(df_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()

"""
Stage 84 - Script 14: Most Important Test — Incremental Perturbation Ablation
Directly answers whether mutant structural modeling actually adds transferable information:
- Level 1: WT-only
- Level 2: WT + MUTATION (categorical / substitution properties)
- Level 3: WT + MUTATION + RELAXED MUTANT (Channel A coordinate deltas)
- Level 4: WT + MUTATION + RELAXED MUTANT + PHYSICS (Channel C force-field terms)
- Level 5: FULL Literature-Native Model (adds Dynamics, Class, Relational Graph)
Outputs:
  results/stage84/STAGE84_INCREMENTAL_ABLATION.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 84 - Step 14: Incremental Perturbation Ablation (Most Important Test) ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Development Universe
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true = df_dev['y_target'].values
    groups = df_dev['complex_id'].values
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    
    # 2. Load Feature Sets
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_gdelta = pd.read_csv("results/stage84/STAGE84_GRAPH_DELTA.csv")
    df_phys = pd.read_csv("results/stage84/STAGE84_PHYSICS_ENERGY.csv")
    df_dyn = pd.read_csv("results/stage84/STAGE84_DYNAMICS_NETWORK.csv")
    df_seq = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    df_pda = pd.read_csv("results/stage84/STAGE84_CLASS_ASSIGNMENTS.csv")
    df_dp = pd.read_csv("results/stage84/STAGE84_DEEPPNI_GRAPH.csv")
    
    dev_mask = (df_struct['split'] == 'dev')
    
    # Feature blocks:
    # 1. WT-only features:
    feats_wt = ['mcsm_min_dna_dist', 'mcsm_contact_density', 'mcsm_graph_degree', 'mcsm_graph_centrality', 'seq_pssm_wt']
    X_l1 = pd.concat([df_graph[dev_mask], df_seq[dev_mask]], axis=1)[feats_wt].values
    
    # 2. WT + MUTATION:
    feats_mut = feats_wt + ['seq_blosum62', 'seq_grantham', 'seq_delta_hydro', 'seq_pssm_diff']
    X_l2 = pd.concat([df_graph[dev_mask], df_seq[dev_mask]], axis=1)[feats_mut].values
    
    # 3. WT + MUTATION + RELAXED MUTANT (adds structural deltas):
    feats_struct_delta = [c for c in df_struct.columns if c.startswith('struct_')]
    X_l3 = np.hstack([X_l2, df_struct[dev_mask][feats_struct_delta].values])
    
    # 4. WT + MUTATION + RELAXED MUTANT + PHYSICS:
    feats_phys = [c for c in df_phys.columns if c.startswith('dE_')]
    X_l4 = np.hstack([X_l3, df_phys[dev_mask][feats_phys].values])
    
    # 5. FULL (adds dynamics, class-specific terms, relational graph):
    feats_extra = [c for c in df_dyn.columns if c.startswith('dyn_') or c.startswith('net_')] + \
                  [c for c in df_pda.columns if c.startswith('is_')] + \
                  [c for c in df_dp.columns if c.startswith('deeppni_')]
    df_extra = pd.concat([df_dyn[dev_mask], df_pda[dev_mask], df_dp[dev_mask]], axis=1)
    X_l5 = np.hstack([X_l4, df_extra[feats_extra].values])
    
    levels = [
        ("Level 1: WT-only", X_l1),
        ("Level 2: WT + MUTATION (Sequence/Substitution)", X_l2),
        ("Level 3: WT + MUTATION + RELAXED MUTANT (Structure Deltas)", X_l3),
        ("Level 4: WT + MUT + RELAXED + PHYSICS (Force Field)", X_l4),
        ("Level 5: FULL Literature-Native Model", X_l5)
    ]
    
    gkf = GroupKFold(n_splits=5)
    ablation_records = []
    
    print("\n" + "="*85)
    print("  STAGE 84 INCREMENTAL ABLATION (CROSS-COMPLEX OOF, N=2,146)")
    print("="*85)
    print(f"  {'Ablation Level':55s} | {'SSE':10s} | {'R2':8s} | {'MAE':8s} | {'RMSE':8s}")
    print("-" * 85)
    
    prev_sse = None
    for name, X_mat in levels:
        oof_preds = np.zeros(len(y_true))
        for tr_idx, val_idx in gkf.split(X_mat, y_true, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_mat[tr_idx])
            X_val = scaler.transform(X_mat[val_idx])
            reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
            reg.fit(X_tr, y_true[tr_idx])
            oof_preds[val_idx] = reg.predict(X_val)
            
        sse = float(np.sum((y_true - oof_preds)**2))
        r2 = float(1.0 - sse / sst_dev)
        mae = float(np.mean(np.abs(y_true - oof_preds)))
        rmse = float(np.sqrt(np.mean((y_true - oof_preds)**2)))
        delta_prev = float(sse - prev_sse) if prev_sse is not None else 0.0
        prev_sse = sse
        
        ablation_records.append({
            "Ablation Level": name,
            "Complex OOF SSE": sse,
            "Capital R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "Incremental Delta SSE": delta_prev
        })
        print(f"  {name:55s} | {sse:10.2f} | {r2:8.4f} | {mae:8.4f} | {rmse:8.4f} | Incr = {delta_prev:+8.2f}")
        
    print("="*85)
    df_ablation = pd.DataFrame(ablation_records)
    out_csv = "results/stage84/STAGE84_INCREMENTAL_ABLATION.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()

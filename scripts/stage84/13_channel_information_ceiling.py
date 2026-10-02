"""
Stage 84 - Script 13: Channel Information Increment & Information Ceiling Experiment
Calculates cross-complex OOF SSE on the clean development pool (2,146 mutations, 458 complexes)
for every literature channel independently, pairwise, and in full combination:
- Baseline: Stage 76
- Channel A: Mutation-specific structure
- Channel B: mCSM atomic graph
- Channel C: Physical energy terms
- Channel D: Dynamics & interaction network
- Channel E: Sequence & evolutionary features
- Channel F: PDA-MutPred class-specific features
- Pairwise channel combinations
- Full Literature-Native Model
Generates:
  results/stage84/STAGE84_CHANNEL_COMPARISON.csv
  results/stage84/STAGE84_INFORMATION_CEILING.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 84 - Step 13: Channel Information Increment & Ceiling Experiment ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Development Pool
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true = df_dev['y_target'].values
    y_s76 = df_dev['y_stage76'].values
    groups = df_dev['complex_id'].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    sse_s76 = float(np.sum((y_true - y_s76)**2))
    r2_s76 = float(1.0 - sse_s76 / sst_dev)
    mae_s76 = float(np.mean(np.abs(y_true - y_s76)))
    rmse_s76 = float(np.sqrt(np.mean((y_true - y_s76)**2)))
    
    print(f"  Development Universe: N = {len(df_dev)}, Complexes = {len(np.unique(groups))}, SST = {sst_dev:.2f}")
    print(f"  Stage 76 Baseline on Dev: SSE = {sse_s76:.2f}, R2 = {r2_s76:.4f}, MAE = {mae_s76:.4f}, RMSE = {rmse_s76:.4f}")
    
    # 2. Load Channel Feature Tables
    df_struct = pd.read_csv("results/stage84/STAGE84_MUTANT_STRUCTURE.csv")
    df_graph = pd.read_csv("results/stage84/STAGE84_ATOMIC_GRAPH.csv")
    df_gdelta = pd.read_csv("results/stage84/STAGE84_GRAPH_DELTA.csv")
    df_phys = pd.read_csv("results/stage84/STAGE84_PHYSICS_ENERGY.csv")
    df_dyn = pd.read_csv("results/stage84/STAGE84_DYNAMICS_NETWORK.csv")
    df_seq = pd.read_csv("results/stage84/STAGE84_SEQUENCE_FEATURES.csv")
    df_pda = pd.read_csv("results/stage84/STAGE84_CLASS_ASSIGNMENTS.csv")
    df_dp = pd.read_csv("results/stage84/STAGE84_DEEPPNI_GRAPH.csv")
    
    # Filter to dev split
    dev_mask = (df_struct['split'] == 'dev')
    df_struct_d = df_struct[dev_mask].reset_index(drop=True)
    df_graph_d = df_graph[dev_mask].reset_index(drop=True)
    df_gdelta_d = df_gdelta[dev_mask].reset_index(drop=True)
    df_phys_d = df_phys[dev_mask].reset_index(drop=True)
    df_dyn_d = df_dyn[dev_mask].reset_index(drop=True)
    df_seq_d = df_seq[dev_mask].reset_index(drop=True)
    df_pda_d = df_pda[dev_mask].reset_index(drop=True)
    df_dp_d = df_dp[dev_mask].reset_index(drop=True)
    
    # Define feature blocks
    feats_A = [c for c in df_struct_d.columns if c.startswith('struct_')]
    feats_B = [c for c in df_graph_d.columns if c.startswith('mcsm_')] + [c for c in df_gdelta_d.columns if c.startswith('graph_')]
    feats_C = [c for c in df_phys_d.columns if c.startswith('dE_')]
    feats_D = [c for c in df_dyn_d.columns if c.startswith('dyn_') or c.startswith('net_')]
    feats_E = [c for c in df_seq_d.columns if c.startswith('seq_')]
    feats_F = [c for c in df_pda_d.columns if c.startswith('is_')]
    feats_DP = [c for c in df_dp_d.columns if c.startswith('deeppni_')]
    
    channels = {
        "Channel A (Structure)": (df_struct_d, feats_A),
        "Channel B (mCSM Graph)": (pd.concat([df_graph_d, df_gdelta_d], axis=1), feats_B),
        "Channel C (Physics)": (df_phys_d, feats_C),
        "Channel D (Dynamics/Network)": (df_dyn_d, feats_D),
        "Channel E (Sequence)": (df_seq_d, feats_E),
        "Channel F (PDA-MutPred Class)": (df_pda_d, feats_F),
        "DeepPNI Graph": (df_dp_d, feats_DP)
    }
    
    # Cross-complex GroupKFold (5 folds)
    gkf = GroupKFold(n_splits=5)
    
    def evaluate_feature_matrix(X_mat):
        oof_preds = np.zeros(len(y_true))
        for train_idx, val_idx in gkf.split(X_mat, y_true, groups=groups):
            X_tr, y_tr = X_mat[train_idx], y_true[train_idx]
            X_val = X_mat[val_idx]
            
            # Use RidgeCV inside training fold with standard scaling
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_val_s = scaler.transform(X_val)
            
            reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
            reg.fit(X_tr_s, y_tr)
            oof_preds[val_idx] = reg.predict(X_val_s)
            
        sse = float(np.sum((y_true - oof_preds)**2))
        r2 = float(1.0 - sse / sst_dev)
        mae = float(np.mean(np.abs(y_true - oof_preds)))
        rmse = float(np.sqrt(np.mean((y_true - oof_preds)**2)))
        return sse, r2, mae, rmse, oof_preds
        
    print("\n  Evaluating Individual Literature Channels (Cross-Complex OOF):")
    channel_records = [
        {"Model / Channel": "Stage 76 Baseline", "SSE": sse_s76, "Capital R2": r2_s76, "MAE": mae_s76, "RMSE": rmse_s76, "Delta SSE": 0.0}
    ]
    
    oof_channel_dict = {"Stage76": y_s76}
    
    for cname, (df_src, flist) in channels.items():
        X_mat = df_src[flist].values
        sse, r2, mae, rmse, preds = evaluate_feature_matrix(X_mat)
        d_sse = sse - sse_s76
        channel_records.append({
            "Model / Channel": cname, "SSE": sse, "Capital R2": r2, "MAE": mae, "RMSE": rmse, "Delta SSE": d_sse
        })
        oof_channel_dict[cname] = preds
        print(f"    {cname:30s} | SSE = {sse:8.2f} | R2 = {r2:7.4f} | MAE = {mae:6.4f} | RMSE = {rmse:6.4f} | Delta = {d_sse:+8.2f}")
        
    # Pairwise Combinations
    pairs = [
        ("A + B (Structure + Graph)", [feats_A, feats_B], [df_struct_d, pd.concat([df_graph_d, df_gdelta_d], axis=1)]),
        ("A + C (Structure + Physics)", [feats_A, feats_C], [df_struct_d, df_phys_d]),
        ("A + D (Structure + Dynamics)", [feats_A, feats_D], [df_struct_d, df_dyn_d]),
        ("A + E (Structure + Sequence)", [feats_A, feats_E], [df_struct_d, df_seq_d]),
        ("B + C (Graph + Physics)", [feats_B, feats_C], [pd.concat([df_graph_d, df_gdelta_d], axis=1), df_phys_d]),
        ("B + D (Graph + Dynamics)", [feats_B, feats_D], [pd.concat([df_graph_d, df_gdelta_d], axis=1), df_dyn_d]),
        ("B + E (Graph + Sequence)", [feats_B, feats_E], [pd.concat([df_graph_d, df_gdelta_d], axis=1), df_seq_d]),
        ("C + D (Physics + Dynamics)", [feats_C, feats_D], [df_phys_d, df_dyn_d]),
        ("C + E (Physics + Sequence)", [feats_C, feats_E], [df_phys_d, df_seq_d]),
        ("D + E (Dynamics + Sequence)", [feats_D, feats_E], [df_dyn_d, df_seq_d])
    ]
    
    print("\n  Evaluating Pairwise Channel Combinations:")
    for pname, f_lists, d_lists in pairs:
        X_p = np.hstack([d[f].values for d, f in zip(d_lists, f_lists)])
        sse, r2, mae, rmse, preds = evaluate_feature_matrix(X_p)
        d_sse = sse - sse_s76
        channel_records.append({
            "Model / Channel": pname, "SSE": sse, "Capital R2": r2, "MAE": mae, "RMSE": rmse, "Delta SSE": d_sse
        })
        print(f"    {pname:30s} | SSE = {sse:8.2f} | R2 = {r2:7.4f} | MAE = {mae:6.4f} | RMSE = {rmse:6.4f} | Delta = {d_sse:+8.2f}")
        
    # Multi-channel combinations
    # A+B+C+D+E
    X_all_5 = np.hstack([
        df_struct_d[feats_A].values,
        pd.concat([df_graph_d, df_gdelta_d], axis=1)[feats_B].values,
        df_phys_d[feats_C].values,
        df_dyn_d[feats_D].values,
        df_seq_d[feats_E].values
    ])
    sse_5, r2_5, mae_5, rmse_5, preds_5 = evaluate_feature_matrix(X_all_5)
    channel_records.append({
        "Model / Channel": "A+B+C+D+E (All Core Channels)", "SSE": sse_5, "Capital R2": r2_5, "MAE": mae_5, "RMSE": rmse_5, "Delta SSE": sse_5 - sse_s76
    })
    
    # FULL Literature-Native Model (A+B+C+D+E+F+DeepPNI)
    X_full = np.hstack([
        X_all_5,
        df_pda_d[feats_F].values,
        df_dp_d[feats_DP].values
    ])
    sse_full, r2_full, mae_full, rmse_full, preds_full = evaluate_feature_matrix(X_full)
    channel_records.append({
        "Model / Channel": "FULL Literature-Native Model", "SSE": sse_full, "Capital R2": r2_full, "MAE": mae_full, "RMSE": rmse_full, "Delta SSE": sse_full - sse_s76
    })
    
    df_channel_comp = pd.DataFrame(channel_records)
    out_csv = "results/stage84/STAGE84_CHANNEL_COMPARISON.csv"
    df_channel_comp.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")
    
    # 3. Information-Ceiling Experiment (Section 22)
    ceiling_records = [
        {"Information Source": "Stage 76 Reference Baseline", "Complex OOF SSE": sse_s76, "Capital R2": r2_s76, "MAE": mae_s76, "RMSE": rmse_s76},
        {"Information Source": "Best Standalone Physical Model (Channel C)", "Complex OOF SSE": channel_records[3]['SSE'], "Capital R2": channel_records[3]['Capital R2'], "MAE": channel_records[3]['MAE'], "RMSE": channel_records[3]['RMSE']},
        {"Information Source": "Best Standalone Graph Model (Channel B)", "Complex OOF SSE": channel_records[2]['SSE'], "Capital R2": channel_records[2]['Capital R2'], "MAE": channel_records[2]['MAE'], "RMSE": channel_records[2]['RMSE']},
        {"Information Source": "Best Standalone Sequence Model (Channel E)", "Complex OOF SSE": channel_records[5]['SSE'], "Capital R2": channel_records[5]['Capital R2'], "MAE": channel_records[5]['MAE'], "RMSE": channel_records[5]['RMSE']},
        {"Information Source": "Best Combined Literature Model (FULL)", "Complex OOF SSE": sse_full, "Capital R2": r2_full, "MAE": mae_full, "RMSE": rmse_full}
    ]
    df_ceiling = pd.DataFrame(ceiling_records)
    ceiling_csv = "results/stage84/STAGE84_INFORMATION_CEILING.csv"
    df_ceiling.to_csv(ceiling_csv, index=False)
    
    print("\n" + "="*85)
    print("  STAGE 84 INFORMATION CEILING AUDIT (CROSS-COMPLEX OOF, N=2,146)")
    print("="*85)
    for r in ceiling_records:
        print(f"  {r['Information Source']:45s} | SSE = {r['Complex OOF SSE']:8.2f} | R2 = {r['Capital R2']:7.4f} | MAE = {r['MAE']:6.4f}")
    print("="*85)
    print(f"  Saved {ceiling_csv}")

if __name__ == '__main__':
    main()

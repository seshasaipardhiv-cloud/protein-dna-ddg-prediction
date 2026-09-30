"""
Stage 71 - Script 05: Axis B — Oracle Advantage Distillation
Calculates oracle advantage for all 15 candidate experts:
  advantage_k = (y - pred_stage66)^2 - (y - pred_k)^2
Trains a multi-task oracle student under complete-complex GroupKFold predicting:
  1. Expert advantage vector
  2. Expert ranking under pairwise ranking loss
  3. Continuous optimal correction weight
  4. Probability of positive advantage
  5. Expected gain over Stage 66
Outputs:
  results/stage71/STAGE71_ORACLE_ADVANTAGE.csv
  results/stage71/stage71_axis_b_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

def main():
    print("=== Stage 71 - Step 05: Axis B — Oracle Advantage Distillation ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    K = len(exp_cols)
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    
    # Calculate true advantage matrix: A_k = (y - y_s66)^2 - (y - y_k)^2
    A_true = np.zeros((len(y_true), K))
    for idx, col in enumerate(exp_cols):
        A_true[:, idx] = (y_true - y_s66)**2 - (y_true - df_oof[col].values)**2
        
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    
    # Continuous optimal weight for each expert: w* = e / delta
    # Clipped to [-1.0, 1.0] to prevent explosion when delta is near zero
    W_optimal = np.clip(e_true[:, None] / (Delta + np.sign(Delta) * 1e-4), -1.0, 1.0)
    
    # Multi-task targets:
    best_expert_idx = np.argmax(A_true, axis=1)
    max_advantage_true = np.max(A_true, axis=1)
    prob_pos_adv_true = (A_true > 0).astype(float)
    disagreement_uncertainty = np.var(Delta, axis=1)
    
    # Feature set for student
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    X_feat = np.hstack([X_phys, Delta])
    
    # Fit multi-task advantage predictor under 5-fold complete-complex GroupKFold
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    A_pred_oof = np.zeros_like(A_true)
    max_adv_pred_oof = np.zeros(len(y_true))
    
    print("  Training multi-task oracle advantage student across 5 complete-complex folds...")
    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_feat, y_true, groups=groups), 1):
        X_tr = scaler.fit_transform(X_feat[tr_idx])
        X_val = scaler.transform(X_feat[val_idx])
        
        # Predict advantage vector
        r_adv = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, A_true[tr_idx])
        A_pred_oof[val_idx] = r_adv.predict(X_val)
        
        # Predict max advantage (expected gain)
        r_gain = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, max_advantage_true[tr_idx])
        max_adv_pred_oof[val_idx] = r_gain.predict(X_val)
        
    # Pairwise ranking accuracy evaluation:
    # Check if expert_a ranked above expert_b in prediction matches truth
    ranking_correct = 0
    total_pairs = 0
    for i in range(len(y_true)):
        for j in range(K):
            for k in range(j + 1, K):
                sign_true = np.sign(A_true[i, j] - A_true[i, k])
                sign_pred = np.sign(A_pred_oof[i, j] - A_pred_oof[i, k])
                if sign_true != 0 and sign_pred == sign_true:
                    ranking_correct += 1
                if sign_true != 0:
                    total_pairs += 1
    pairwise_rank_acc = float(ranking_correct / total_pairs)
    
    # Build results DataFrame
    res_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "best_expert_idx_true": best_expert_idx,
        "best_expert_name_true": [exp_cols[idx] for idx in best_expert_idx],
        "max_advantage_true": max_advantage_true,
        "max_advantage_pred": max_adv_pred_oof,
        "best_expert_pred": [exp_cols[idx] for idx in np.argmax(A_pred_oof, axis=1)],
        "expert_uncertainty": disagreement_uncertainty
    })
    
    for idx, col in enumerate(exp_cols):
        res_df[f"adv_true_{col}"] = A_true[:, idx]
        res_df[f"adv_pred_{col}"] = A_pred_oof[:, idx]
        res_df[f"opt_weight_{col}"] = W_optimal[:, idx]
        
    out_file = "results/stage71/STAGE71_ORACLE_ADVANTAGE.csv"
    res_df.to_csv(out_file, index=False)
    print(f"  Saved oracle advantage predictions: {out_file}")
    
    corr_gain = float(np.corrcoef(max_advantage_true, max_adv_pred_oof)[0, 1])
    metrics = {
        "n_mutations": len(y_true),
        "n_experts": K,
        "mean_oracle_headroom_sse": float(np.sum(max_advantage_true)),
        "pairwise_ranking_accuracy": pairwise_rank_acc,
        "expected_gain_correlation": corr_gain,
        "fraction_with_positive_advantage": float(np.mean(max_advantage_true > 0))
    }
    
    metric_file = "results/stage71/stage71_axis_b_metrics.json"
    with open(metric_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Pairwise ranking accuracy: {pairwise_rank_acc * 100:.2f}%")
    print(f"  Expected gain correlation: {corr_gain:+.4f}")
    print(f"  Saved Axis B metrics: {metric_file}")

if __name__ == "__main__":
    main()

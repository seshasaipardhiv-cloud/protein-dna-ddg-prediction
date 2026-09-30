"""
Stage 72 - Script 04: Tail Direction & Sign Model
Builds dedicated directional models predicting:
  sign(e | structure, mutation) and P(e > 0)
Evaluates directional accuracy under complete-complex GroupKFold.
Outputs:
  results/stage72/stage72_tail_sign_predictions.csv
  results/stage72/stage72_tail_sign_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 72 - Step 04: Tail Direction & Sign Model ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    sign_true = (e_true > 0).astype(int)
    groups = df_dev['complex_id'].values
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    X_all = np.hstack([X_phys, Delta])
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    p_pos_oof = np.zeros(len(e_true))
    
    print("  Fitting directional sign model under complete-complex GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_all, sign_true, groups=groups):
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_val = scaler.transform(X_all[val_idx])
        
        clf = LogisticRegression(C=0.1, penalty='l2', solver='lbfgs', max_iter=200, random_state=42)
        clf.fit(X_tr, sign_true[tr_idx])
        p_pos_oof[val_idx] = clf.predict_proba(X_val)[:, 1]
        
    pred_sign = np.where(p_pos_oof >= 0.5, 1, -1)
    true_sign = np.where(e_true > 0, 1, -1)
    
    acc_overall = float(np.mean(pred_sign == true_sign) * 100)
    
    # Directional accuracy on tail events
    df_tail = pd.read_csv("results/stage72/STAGE72_TAIL_ANALYSIS.csv")
    is_tail = df_tail['is_tail_true'].values == 1
    acc_tail = float(np.mean(pred_sign[is_tail] == true_sign[is_tail]) * 100)
    
    print(f"  Overall Directional Accuracy: {acc_overall:.2f}%")
    print(f"  Tail-Event Directional Accuracy: {acc_tail:.2f}%")
    
    sign_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "residual_e": e_true,
        "true_sign": true_sign,
        "prob_positive": p_pos_oof,
        "predicted_sign": pred_sign,
        "directional_confidence": np.abs(p_pos_oof - 0.5) * 2.0
    })
    
    out_file = "results/stage72/stage72_tail_sign_predictions.csv"
    sign_df.to_csv(out_file, index=False)
    print(f"  Saved sign predictions: {out_file}")
    
    metrics = {
        "overall_sign_accuracy": acc_overall,
        "tail_sign_accuracy": acc_tail,
        "mean_confidence": float(np.mean(sign_df['directional_confidence']))
    }
    with open("results/stage72/stage72_tail_sign_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()

"""
Stage 72 - Script 03: Tail-Event Discovery & Categorization
Quantifies error tail quantiles on development data (N=1180):
  - Ordinary: |e| < q75
  - Elevated: q75 <= |e| < q90
  - Strong: q90 <= |e| < q97.5
  - Extreme: |e| >= q97.5
Trains a calibrated classifier under complete-complex GroupKFold to predict:
  p_tail = P(|e| >= q90 | X_structure)
Outputs:
  results/stage72/STAGE72_TAIL_ANALYSIS.csv
  results/stage72/stage72_tail_thresholds.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 72 - Step 03: Tail-Event Discovery & Categorization ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    abs_e = np.abs(e_true)
    groups = df_dev['complex_id'].values
    
    # Compute developmental tail quantiles
    q75 = float(np.percentile(abs_e, 75))
    q90 = float(np.percentile(abs_e, 90))
    q97_5 = float(np.percentile(abs_e, 97.5))
    
    is_tail = (abs_e >= q90).astype(int)
    is_extreme = (abs_e >= q97_5).astype(int)
    
    # Physical and discrepancy features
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
    
    # Fit calibrated classifier under 5-fold complete-complex GroupKFold
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    p_tail_oof = np.zeros(len(e_true))
    p_extreme_oof = np.zeros(len(e_true))
    
    for tr_idx, val_idx in gkf.split(X_all, is_tail, groups=groups):
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_val = scaler.transform(X_all[val_idx])
        
        clf_tail = LogisticRegression(C=0.1, penalty='l2', solver='lbfgs', max_iter=200, random_state=42)
        clf_tail.fit(X_tr, is_tail[tr_idx])
        p_tail_oof[val_idx] = clf_tail.predict_proba(X_val)[:, 1]
        
        clf_ext = LogisticRegression(C=0.05, penalty='l2', solver='lbfgs', max_iter=200, random_state=42)
        clf_ext.fit(X_tr, is_extreme[tr_idx])
        p_extreme_oof[val_idx] = clf_ext.predict_proba(X_val)[:, 1]
        
    tail_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "y_true": y_true,
        "y_stage66": y_s66,
        "residual_e": e_true,
        "abs_residual": abs_e,
        "is_tail_true": is_tail,
        "is_extreme_true": is_extreme,
        "pred_p_tail": p_tail_oof,
        "pred_p_extreme": p_extreme_oof,
        "tail_regime": [
            "extreme" if a >= q97_5 else ("strong" if a >= q90 else ("elevated" if a >= q75 else "ordinary"))
            for a in abs_e
        ]
    })
    
    out_file = "results/stage72/STAGE72_TAIL_ANALYSIS.csv"
    tail_df.to_csv(out_file, index=False)
    print(f"  Saved tail analysis: {out_file}")
    
    thresholds = {
        "q75": q75,
        "q90": q90,
        "q97_5": q97_5,
        "tail_auc_oof": float(np.mean(p_tail_oof[is_tail == 1]) - np.mean(p_tail_oof[is_tail == 0])),
        "mean_tail_prob_on_tails": float(np.mean(p_tail_oof[is_tail == 1])),
        "mean_tail_prob_on_ordinary": float(np.mean(p_tail_oof[is_tail == 0]))
    }
    with open("results/stage72/stage72_tail_thresholds.json", "w") as f:
        json.dump(thresholds, f, indent=2)
    print(f"  q75={q75:.4f}, q90={q90:.4f}, q97.5={q97_5:.4f}")
    print(f"  Mean P(tail) on actual tails: {thresholds['mean_tail_prob_on_tails']:.4f} vs non-tails: {thresholds['mean_tail_prob_on_ordinary']:.4f}")

if __name__ == "__main__":
    main()

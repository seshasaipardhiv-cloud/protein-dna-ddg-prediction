"""
Stage 73 - Script 04: Multi-Quantile Residual Field
Trains monotonic quantile regression models across 7 quantiles:
  tau in [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
under complete-complex GroupKFold.
Enforces monotonic ordering q10 <= q25 <= ... <= q97.5 to yield a valid,
uncertainty-aware predictive interval [q10, q97.5] for Stage 66 residual error.
Outputs:
  results/stage73/STAGE73_QUANTILES.csv
  results/stage73/stage73_quantile_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 73 - Step 04: Multi-Quantile Residual Field ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    groups = df_dev['complex_id'].values
    N = len(y_true)
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    
    quantiles = [0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975]
    q_names = ["q10", "q25", "q50", "q75", "q90", "q95", "q97_5"]
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    # Store predictions for each quantile
    Q_pred = {q: np.zeros(N) for q in q_names}
    
    print("  Fitting monotonic multi-quantile field across GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_phys, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_phys[tr_idx])
        X_val = scaler.transform(X_phys[val_idx])
        
        # Fit models for each quantile
        fold_q_preds = []
        for tau, name in zip(quantiles, q_names):
            qr = QuantileRegressor(quantile=tau, alpha=1.0, solver='highs')
            qr.fit(X_tr, e_true[tr_idx])
            pred_val = qr.predict(X_val)
            fold_q_preds.append(pred_val)
            
        fold_q_matrix = np.column_stack(fold_q_preds)
        # Monotonic sorting to ensure q_i <= q_{i+1}
        fold_q_matrix = np.sort(fold_q_matrix, axis=1)
        
        for idx, name in enumerate(q_names):
            Q_pred[name][val_idx] = fold_q_matrix[:, idx]
            
    # Interval metrics
    interval_80 = Q_pred['q90'] - Q_pred['q10']
    interval_85 = Q_pred['q97_5'] - Q_pred['q10']
    
    # Empirical coverage: fraction of true residuals within [q10, q90] and [q10, q97_5]
    cov_80 = float(np.mean((e_true >= Q_pred['q10']) & (e_true <= Q_pred['q90'])))
    cov_85 = float(np.mean((e_true >= Q_pred['q10']) & (e_true <= Q_pred['q97_5'])))
    
    print(f"  Quantile Coverage [q10, q90]:   {cov_80*100:.1f}% (Nominal: 80.0%)")
    print(f"  Quantile Coverage [q10, q97.5]: {cov_85*100:.1f}% (Nominal: 87.5%)")
    print(f"  Median 80% Interval Width:      {float(np.median(interval_80)):.3f} kcal/mol")
    
    df_q = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "residual_e_true": e_true,
        "q10": Q_pred['q10'],
        "q25": Q_pred['q25'],
        "q50": Q_pred['q50'],
        "q75": Q_pred['q75'],
        "q90": Q_pred['q90'],
        "q95": Q_pred['q95'],
        "q97_5": Q_pred['q97_5'],
        "interval_width_80": interval_80,
        "interval_width_87_5": interval_85,
        "zero_in_interval_80": ((0.0 >= Q_pred['q10']) & (0.0 <= Q_pred['q90'])).astype(int)
    })
    
    out_csv = "results/stage73/STAGE73_QUANTILES.csv"
    df_q.to_csv(out_csv, index=False)
    print(f"  Saved multi-quantile field: {out_csv}")
    
    metrics = {
        "n_samples": N,
        "quantiles": quantiles,
        "coverage_q10_q90": cov_80,
        "coverage_q10_q97_5": cov_85,
        "median_interval_width_80": float(np.median(interval_80)),
        "median_interval_width_87_5": float(np.median(interval_85))
    }
    with open("results/stage73/stage73_quantile_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()

"""
Stage 73 - Script 05: Extreme-Value Tail Specialist & Exceedance Model
Estimates the extreme tail distribution (|e| >= 2.0) under complete-complex GroupKFold:
  1. Models tail exceedance (|e| - 2.0)+ using Generalized Pareto/Huber scaling
  2. Evaluates reweighting schemes: squared-error, Huber, focal, inverse-frequency
  3. Predicts conditional extreme sign P(e > 0 | extreme)
  4. Generates candidate extreme specialist correction:
       c_extreme = P(|e| >= 2) * sign_extreme * (2.0 + expected_exceedance)
Outputs:
  results/stage73/STAGE73_EXTREME_VALUE.csv
  results/stage73/stage73_extreme_value_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor, RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 73 - Step 05: Extreme-Value Tail Specialist ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dist = pd.read_csv("results/stage73/STAGE73_RESIDUAL_DISTRIBUTION.csv")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    abs_e = np.abs(e_true)
    groups = df_dev['complex_id'].values
    N = len(y_true)
    
    # Exceedance above 2.0 kcal/mol threshold
    threshold = 2.0
    is_extreme = (abs_e >= threshold).astype(int)
    exceedance = np.maximum(abs_e - threshold, 0.0)
    extreme_sign = (e_true[is_extreme == 1] > 0).astype(int)
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    pred_exceedance_oof = np.zeros(N)
    pred_extreme_sign_oof = np.zeros(N)
    pred_c_specialist_oof = np.zeros(N)
    
    # Focal reweighting for extreme tail specialist: w_i = (1 + abs_e)^1.2
    focal_weights = np.clip((1.0 + abs_e)**1.2, 1.0, 6.0)
    
    print("  Fitting extreme exceedance model and focal specialist under GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_phys, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_phys[tr_idx])
        X_val = scaler.transform(X_phys[val_idx])
        
        # 1. Exceedance model: Huber regressor predicting (abs_e - 2.0)+
        reg_exc = HuberRegressor(epsilon=1.35, max_iter=300).fit(X_tr, exceedance[tr_idx])
        pred_exceedance_oof[val_idx] = np.maximum(reg_exc.predict(X_val), 0.0)
        
        # 2. Extreme sign classifier on mutations with substantial residual (|e| >= 1.0)
        strong_tr = abs_e[tr_idx] >= 1.0
        if np.sum(strong_tr) > 20:
            clf_sgn = LogisticRegression(C=0.1, max_iter=300, random_state=42)
            clf_sgn.fit(X_tr[strong_tr], (e_true[tr_idx][strong_tr] > 0).astype(int))
            pred_extreme_sign_oof[val_idx] = clf_sgn.predict_proba(X_val)[:, 1]
        else:
            pred_extreme_sign_oof[val_idx] = 0.5
            
        # 3. Focal-reweighted residual specialist
        r_focal = RidgeCV(alphas=np.logspace(0, 4, 25))
        # RidgeCV sample weight
        r_focal.fit(X_tr, e_true[tr_idx], sample_weight=focal_weights[tr_idx])
        pred_c_specialist_oof[val_idx] = r_focal.predict(X_val)
        
    p_extreme = df_dist['prob_abs_ge_2'].values
    sgn_factor = 2.0 * pred_extreme_sign_oof - 1.0
    expected_extreme_mag = threshold + pred_exceedance_oof
    
    # Candidate extreme correction
    c_extreme_probabilistic = p_extreme * sgn_factor * expected_extreme_mag
    
    # Evaluate performance on true extreme cases (|e| >= 2.0)
    n_extreme_cases = int(np.sum(is_extreme))
    sse_extreme_base = float(np.sum(e_true[is_extreme == 1]**2))
    
    # Bounded candidate correction: clip to [-1.8, 1.8]
    c_extreme_bounded = np.clip(c_extreme_probabilistic, -1.8, 1.8)
    sse_extreme_after = float(np.sum((e_true[is_extreme == 1] - c_extreme_bounded[is_extreme == 1])**2))
    dsse_extreme = sse_extreme_after - sse_extreme_base
    
    print(f"  Extreme Mutations (|e| >= 2.0): N = {n_extreme_cases} ({n_extreme_cases/N*100:.1f}%)")
    print(f"  Base SSE on Extreme Tail:       {sse_extreme_base:.2f}")
    print(f"  Corrected SSE on Extreme Tail:  {sse_extreme_after:.2f} (dSSE: {dsse_extreme:+.2f})")
    
    df_out = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "residual_e_true": e_true,
        "is_extreme_true": is_extreme,
        "prob_extreme_pred": p_extreme,
        "pred_exceedance": pred_exceedance_oof,
        "prob_extreme_sign_pos": pred_extreme_sign_oof,
        "expected_extreme_magnitude": expected_extreme_mag,
        "c_extreme_probabilistic": c_extreme_probabilistic,
        "c_focal_specialist": pred_c_specialist_oof,
        "c_extreme_bounded": c_extreme_bounded
    })
    
    out_csv = "results/stage73/STAGE73_EXTREME_VALUE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved extreme value models: {out_csv}")
    
    metrics = {
        "n_samples": N,
        "n_extreme_cases": n_extreme_cases,
        "sse_extreme_baseline": sse_extreme_base,
        "sse_extreme_corrected": sse_extreme_after,
        "delta_sse_extreme": dsse_extreme,
        "mean_predicted_exceedance": float(np.mean(pred_exceedance_oof)),
        "mean_extreme_probability": float(np.mean(p_extreme))
    }
    with open("results/stage73/stage73_extreme_value_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()

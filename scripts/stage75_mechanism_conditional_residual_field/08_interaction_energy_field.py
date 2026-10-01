"""
Stage 75 - Script 08: Low-Rank Physical Mechanism Interaction Energy Field
Models cross-mechanism non-linear interaction terms:
  - charge x burial, charge x DNA distance, charge x electrostatic environment
  - volume x packing, volume x buried fraction
  - H-bond x donor/acceptor density, H-bond x solvent exposure
  - aromaticity x stacking, electrostatic x contact density, packing x graph density
Evaluates low-rank factorizations across ranks [2, 4, 8, 16] under complete-complex GroupKFold.
Outputs:
  results/stage75/stage75_interaction_metrics.json
  results/stage75/stage75_interactions_dev.npy
  results/stage75/stage75_interactions_bench.npy
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV, HuberRegressor
from sklearn.preprocessing import StandardScaler

def construct_interaction_matrix(df):
    chg = df['delta_charge'].values
    vol = df['delta_volume'].values / 50.0
    sasa = df['mut_sasa'].values / 200.0
    burial = 1.0 - np.clip(sasa, 0.0, 1.0)
    dna_dist = df['min_dna_distance'].values
    dna_prox = 1.0 / (dna_dist + 1.0)
    elec = df['delta_elec_energy'].values
    pack = df['contact_density'].values
    tot_cont = df['total_contacts'].values / 10.0
    hb_dis = df['is_hb_disrupted'].values
    don_acc = df['delta_donors'].values + df['delta_acceptors'].values
    arom = df['delta_aromatic'].values
    
    terms = [
        chg * burial,
        chg * dna_prox,
        chg * elec,
        vol * pack,
        vol * burial,
        hb_dis * don_acc,
        hb_dis * sasa,
        arom * pack,
        elec * pack,
        dna_prox * chg,
        pack * tot_cont,
        elec * dna_prox,
        vol * elec,
        chg * pack
    ]
    return np.column_stack(terms)

def main():
    print("=== Stage 75 - Step 08: Physical Mechanism Interaction Terms ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_mech_dev = pd.read_parquet("results/stage75/stage75_mech_feat_dev.parquet")
    df_mech_bench = pd.read_parquet("results/stage75/stage75_mech_feat_bench.parquet")
    
    df_oof73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_oof73['y_true'].values
    y_s73_dev = df_oof73['y_stage73'].values
    e73_dev = y_true_dev - y_s73_dev
    complexes_dev = df_mech_dev['complex_id'].values
    
    M_dev = construct_interaction_matrix(df_mech_dev)
    M_bench = construct_interaction_matrix(df_mech_bench)
    
    scaler = StandardScaler().fit(M_dev)
    Z_inter_dev = scaler.transform(M_dev)
    Z_inter_bench = scaler.transform(M_bench)
    
    # 1. Compare Ranks [2, 4, 8, 12] via GroupKFold
    rank_candidates = [2, 4, 8, 12]
    gkf = GroupKFold(n_splits=5)
    
    rank_eval = {}
    print("\n  Evaluating Low-Rank Interaction Factorization (Complete-Complex GroupKFold):")
    print(f"  {'Rank':<6} | {'CV MSE':>10} | {'CV MAE':>8} | {'CV Pearson r':>14} | {'Variance Explained':>20}")
    print("  " + "-"*65)
    
    best_rank = 4
    best_mse = float('inf')
    best_oof_preds = np.zeros(len(e73_dev))
    
    for r in rank_candidates:
        oof_preds = np.zeros(len(e73_dev))
        
        for tr_idx, va_idx in gkf.split(Z_inter_dev, e73_dev, groups=complexes_dev):
            svd = TruncatedSVD(n_components=r, random_state=42).fit(Z_inter_dev[tr_idx])
            L_tr = svd.transform(Z_inter_dev[tr_idx])
            L_va = svd.transform(Z_inter_dev[va_idx])
            
            reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(L_tr, e73_dev[tr_idx])
            oof_preds[va_idx] = reg.predict(L_va)
            
        cv_mse = float(np.mean((e73_dev - oof_preds)**2))
        cv_mae = float(np.mean(np.abs(e73_dev - oof_preds)))
        cv_r = float(np.corrcoef(e73_dev, oof_preds)[0, 1])
        
        full_svd = TruncatedSVD(n_components=r, random_state=42).fit(Z_inter_dev)
        var_exp = float(np.sum(full_svd.explained_variance_ratio_) * 100)
        
        print(f"  {r:<6} | {cv_mse:10.4f} | {cv_mae:8.4f} | {cv_r:+14.4f} | {var_exp:19.1f}%")
        rank_eval[str(r)] = {
            "rank": r,
            "cv_mse": cv_mse,
            "cv_mae": cv_mae,
            "cv_r": cv_r,
            "explained_variance_pct": var_exp
        }
        
        if cv_mse < best_mse:
            best_mse = cv_mse
            best_rank = r
            best_oof_preds = oof_preds.copy()
            
    print(f"\n  Selected Optimal Interaction Rank: R* = {best_rank}")
    
    # 2. Fit Final Low-Rank Model
    final_svd = TruncatedSVD(n_components=best_rank, random_state=42).fit(Z_inter_dev)
    L_dev_final = final_svd.transform(Z_inter_dev)
    L_bench_final = final_svd.transform(Z_inter_bench)
    
    reg_inter = HuberRegressor(epsilon=1.35, max_iter=300).fit(L_dev_final, e73_dev)
    pred_inter_bench = reg_inter.predict(L_bench_final)
    
    np.save("results/stage75/stage75_interactions_dev.npy", best_oof_preds)
    np.save("results/stage75/stage75_interactions_bench.npy", pred_inter_bench)
    
    metrics = {
        "rank_evaluations": rank_eval,
        "selected_rank": best_rank,
        "dev_interaction_mse": best_mse,
        "dev_interaction_r": float(np.corrcoef(e73_dev, best_oof_preds)[0, 1])
    }
    with open("results/stage75/stage75_interaction_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_interaction_metrics.json")

if __name__ == "__main__":
    main()

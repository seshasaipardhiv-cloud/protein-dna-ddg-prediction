"""
Stage 75 - Script 04: Unsupervised Latent Mutation Mechanism Discovery
Discovers latent physical mutation mechanisms by clustering structural/chemical delta spaces:
  - Tests candidate mechanism counts K in [4, 6, 8, 10, 12] under complete-complex GroupKFold
  - Selects optimal K* based on cluster residual separation and log-likelihood
  - Computes soft mechanism posteriors pi_ik = P(mechanism_k | x_i) for dev and benchmark
Outputs:
  results/stage75/STAGE75_MECHANISM_POSTERIORS.csv
  results/stage75/stage75_mechanism_selection.json
  results/stage75/stage75_mech_posteriors_dev.npy
  results/stage75/stage75_mech_posteriors_bench.npy
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("=== Stage 75 - Step 04: Latent Mutation Mechanism Discovery ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_mech_dev = pd.read_parquet("results/stage75/stage75_mech_feat_dev.parquet")
    df_mech_bench = pd.read_parquet("results/stage75/stage75_mech_feat_bench.parquet")
    
    df_oof73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_oof73['y_true'].values
    y_s73_dev = df_oof73['y_stage73'].values
    e73_dev = y_true_dev - y_s73_dev
    abs_e73_dev = np.abs(e73_dev)
    complexes_dev = df_mech_dev['complex_id'].values
    
    feature_cols = [c for c in df_mech_dev.columns if c not in ['complex_id', 'mutation_id']]
    X_dev = df_mech_dev[feature_cols].values
    X_bench = df_mech_bench[feature_cols].values
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    pca = PCA(n_components=12, random_state=42).fit(Z_dev)
    Z_pca_dev = pca.transform(Z_dev)
    Z_pca_bench = pca.transform(Z_bench)
    
    # 1. Evaluate K in [4, 6, 8, 10, 12] under 5-Fold GroupKFold
    k_candidates = [4, 6, 8, 10, 12]
    gkf = GroupKFold(n_splits=5)
    
    k_eval = {}
    print("\n  Evaluating Mechanism Count K under complete-complex GroupKFold:")
    print(f"  {'K':<4} | {'CV Mean Log-Likelihood':>24} | {'Residual Separation F-Stat':>28} | {'Tail Separation':>16}")
    print("  " + "-"*78)
    
    best_k = 8
    best_score = -float('inf')
    
    for k in k_candidates:
        ll_folds = []
        oof_posteriors = np.zeros((len(e73_dev), k))
        
        for tr_idx, va_idx in gkf.split(Z_pca_dev, e73_dev, groups=complexes_dev):
            gmm = GaussianMixture(n_components=k, covariance_type='diag', random_state=42, n_init=3)
            gmm.fit(Z_pca_dev[tr_idx])
            ll_folds.append(gmm.score(Z_pca_dev[va_idx]))
            oof_posteriors[va_idx] = gmm.predict_proba(Z_pca_dev[va_idx])
            
        mean_ll = float(np.mean(ll_folds))
        
        # Measure residual separation: weighted variance of cluster means vs within cluster variance
        cluster_assignments = np.argmax(oof_posteriors, axis=1)
        grand_mean = np.mean(e73_dev)
        ss_between = 0.0
        ss_within = 0.0
        tail_rates = []
        
        for c_id in range(k):
            m = cluster_assignments == c_id
            if np.sum(m) > 0:
                n_c = np.sum(m)
                mean_c = np.mean(e73_dev[m])
                ss_between += n_c * (mean_c - grand_mean)**2
                ss_within += np.sum((e73_dev[m] - mean_c)**2)
                tail_rates.append(float(np.mean(abs_e73_dev[m] >= 1.0)))
                
        f_stat = float((ss_between / (k - 1)) / (ss_within / (len(e73_dev) - k) + 1e-8))
        tail_spread = float(np.max(tail_rates) - np.min(tail_rates)) if tail_rates else 0.0
        
        composite_score = mean_ll + 2.0 * np.log(max(1.0, f_stat))
        
        print(f"  {k:<4} | {mean_ll:24.4f} | {f_stat:28.4f} | {tail_spread:16.4f}")
        k_eval[str(k)] = {
            "mean_log_likelihood": mean_ll,
            "f_stat": f_stat,
            "tail_spread": tail_spread,
            "composite_score": composite_score
        }
        
        if composite_score > best_score:
            best_score = composite_score
            best_k = k
            
    print(f"\n  Selected Optimal Mechanism Count: K* = {best_k}")
    
    # 2. Fit Final GMM on Full Development Data
    final_gmm = GaussianMixture(n_components=best_k, covariance_type='diag', random_state=42, n_init=5)
    final_gmm.fit(Z_pca_dev)
    
    posteriors_dev = final_gmm.predict_proba(Z_pca_dev)
    posteriors_bench = final_gmm.predict_proba(Z_pca_bench)
    
    np.save("results/stage75/stage75_mech_posteriors_dev.npy", posteriors_dev)
    np.save("results/stage75/stage75_mech_posteriors_bench.npy", posteriors_bench)
    
    # Mechanism characterization on development cohort
    mech_profiles = []
    print("\n  Discovered Mechanism Characteristics (Development Cohort):")
    print(f"  {'Mech ID':<8} | {'Prevalence':>11} | {'Mean Residual':>14} | {'Std Residual':>13} | {'P(|e|>=1)':>10} | {'P(|e|>=2)':>10}")
    print("  " + "-"*75)
    
    for c_id in range(best_k):
        weights = posteriors_dev[:, c_id]
        total_w = float(np.sum(weights))
        prev = total_w / len(e73_dev) * 100.0
        weighted_mean = float(np.sum(weights * e73_dev) / total_w)
        weighted_var = float(np.sum(weights * (e73_dev - weighted_mean)**2) / total_w)
        weighted_std = float(np.sqrt(weighted_var))
        p_tail1 = float(np.sum(weights * (abs_e73_dev >= 1.0)) / total_w)
        p_tail2 = float(np.sum(weights * (abs_e73_dev >= 2.0)) / total_w)
        
        print(f"  Mech {c_id:<3} | {prev:10.1f}% | {weighted_mean:+14.4f} | {weighted_std:13.4f} | {p_tail1:10.4f} | {p_tail2:10.4f}")
        
        mech_profiles.append({
            "mechanism_id": c_id,
            "prevalence_pct": prev,
            "weighted_residual_mean": weighted_mean,
            "weighted_residual_std": weighted_std,
            "prob_tail_ge_1": p_tail1,
            "prob_tail_ge_2": p_tail2
        })
        
    # 3. Save STAGE75_MECHANISM_POSTERIORS.csv for benchmark
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    df_post_bench = pd.DataFrame(
        posteriors_bench,
        columns=[f"mech_prob_{i}" for i in range(best_k)]
    )
    df_post_bench.insert(0, "mutation_id", df_s73_bench['mutation_id'])
    df_post_bench.insert(1, "complex_id", df_s73_bench['complex_id'])
    df_post_bench.insert(2, "wild_type", df_s73_bench['wild_type'])
    df_post_bench.insert(3, "mutant", df_s73_bench['mutant'])
    df_post_bench["primary_mechanism"] = np.argmax(posteriors_bench, axis=1)
    df_post_bench["primary_mechanism_confidence"] = np.max(posteriors_bench, axis=1)
    
    out_csv = "results/stage75/STAGE75_MECHANISM_POSTERIORS.csv"
    df_post_bench.to_csv(out_csv, index=False)
    print(f"\n  Saved STAGE75_MECHANISM_POSTERIORS.csv ({len(df_post_bench)} rows)")
    
    selection_record = {
        "candidate_k_evaluations": k_eval,
        "selected_k": best_k,
        "mechanism_profiles": mech_profiles
    }
    with open("results/stage75/stage75_mechanism_selection.json", "w") as f:
        json.dump(selection_record, f, indent=2)
    print("  Saved stage75_mechanism_selection.json")

if __name__ == "__main__":
    main()

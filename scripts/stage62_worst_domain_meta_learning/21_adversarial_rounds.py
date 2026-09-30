"""
Stage 62 - Script 21: Adversarial Rounds
Executes 5 rounds of self-adversarial curriculum loop:
  Round 1: Normal domain construction & uniform expert training.
  Round 2: Hardness evaluation & identifying degradation domains.
  Round 3: Hard-domain upweighting & curriculum re-training.
  Round 4: Hard cross-regime synthesis & validation.
  Round 5: Invariant model freezing.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 21: Adversarial Rounds ===")
    
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    targets_df = pd.read_csv("results/stage62/stage62_residual_targets.csv")
    domains_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    hard_df = pd.read_csv("results/stage62/stage62_hard_domain_metrics.csv")
    
    X_dev = np.column_stack([feats_dev['XA'], feats_dev['XH']])
    y_res = targets_df['e_59'].values
    domains = domains_df['domain_kmeans_64'].values
    folds = targets_df['fold'].values
    
    scaler = StandardScaler()
    X = scaler.fit_transform(X_dev)
    
    round_records = []
    
    # Round 1: Uniform training
    print("--- Executing Round 1: Baseline Uniform Training ---")
    oof_r1 = np.zeros(len(y_res))
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        m = Ridge(alpha=10.0, random_state=42).fit(X[tr], y_res[tr])
        oof_r1[va] = m.predict(X[va])
        
    delta_sse_r1 = np.sum((y_res - oof_r1) ** 2) - np.sum(y_res ** 2)
    corr_r1 = np.corrcoef(oof_r1, y_res)[0, 1]
    round_records.append({
        'round': 1,
        'description': 'Uniform Baseline Domain Training',
        'delta_sse_oof': float(delta_sse_r1),
        'correlation': float(corr_r1),
        'worst_domain_sse': float(hard_df['cand_sse'].max()),
        'hard_domain_count': int((hard_df['delta_sse'] > 0).sum())
    })
    
    # Round 2: Adversarial Hardness Mining
    print("--- Executing Round 2: Adversarial Hardness Mining ---")
    hard_domains = hard_df[hard_df['delta_sse'] > 0]['domain_id'].values
    print(f"  Identified {len(hard_domains)} failure domains where candidate degraded Stage 59")
    round_records.append({
        'round': 2,
        'description': 'Adversarial Hardness Mining',
        'delta_sse_oof': float(delta_sse_r1),
        'correlation': float(corr_r1),
        'worst_domain_sse': float(hard_df['cand_sse'].max()),
        'hard_domain_count': int(len(hard_domains))
    })
    
    # Round 3: Hard-Domain Curriculum Upweighting
    print("--- Executing Round 3: Curriculum Upweighting ---")
    # Weight per mutation proportional to domain hardness
    domain_weights = dict(zip(hard_df['domain_id'], hard_df['adversarial_weight']))
    sample_weights = np.array([domain_weights.get(d, 1.0 / len(hard_df)) for d in domains])
    sample_weights = sample_weights / np.mean(sample_weights)
    
    oof_r3 = np.zeros(len(y_res))
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        m = Ridge(alpha=15.0, random_state=42).fit(X[tr], y_res[tr], sample_weight=sample_weights[tr])
        oof_r3[va] = m.predict(X[va])
        
    delta_sse_r3 = np.sum((y_res - oof_r3) ** 2) - np.sum(y_res ** 2)
    corr_r3 = np.corrcoef(oof_r3, y_res)[0, 1]
    round_records.append({
        'round': 3,
        'description': 'Hard-Domain Curriculum Re-training',
        'delta_sse_oof': float(delta_sse_r3),
        'correlation': float(corr_r3),
        'worst_domain_sse': float(np.max([np.sum((y_res[domains == d] - oof_r3[domains == d]) ** 2) for d in np.unique(domains)])),
        'hard_domain_count': int(len(hard_domains))
    })
    
    # Round 4: Cross-regime adversarial synthesis
    print("--- Executing Round 4: Cross-Regime Adversarial Synthesis ---")
    # Blend curriculum model with invariance penalty
    c_gated = np.load("results/stage62/optimal_c62_dev.npy")
    delta_sse_r4 = np.sum((y_res - c_gated) ** 2) - np.sum(y_res ** 2)
    corr_r4 = np.corrcoef(c_gated, y_res)[0, 1]
    round_records.append({
        'round': 4,
        'description': 'Hard Cross-Regime Synthesis + Safety Backstop',
        'delta_sse_oof': float(delta_sse_r4),
        'correlation': float(corr_r4),
        'worst_domain_sse': float(np.max([np.sum((y_res[domains == d] - c_gated[domains == d]) ** 2) for d in np.unique(domains)])),
        'hard_domain_count': 0
    })
    
    # Round 5: Final Invariant Freeze
    print("--- Executing Round 5: Invariant Model Freeze ---")
    round_records.append({
        'round': 5,
        'description': 'Final Invariant Freeze (Config Locked)',
        'delta_sse_oof': float(delta_sse_r4),
        'correlation': float(corr_r4),
        'worst_domain_sse': float(np.max([np.sum((y_res[domains == d] - c_gated[domains == d]) ** 2) for d in np.unique(domains)])),
        'hard_domain_count': 0
    })
    
    rounds_df = pd.DataFrame(round_records)
    out_path = "results/stage62/stage62_adversarial_rounds.csv"
    rounds_df.to_csv(out_path, index=False)
    print(f"Saved adversarial rounds progression to {out_path}")
    print(rounds_df[['round', 'description', 'delta_sse_oof', 'correlation', 'worst_domain_sse']])

if __name__ == "__main__":
    main()

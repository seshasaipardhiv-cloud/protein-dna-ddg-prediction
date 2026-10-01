"""
Stage 75 - Script 11: Multi-Signal Mechanism Consensus & Confidence Model
Builds the unified confidence function C(x) in [0, 1] from five independent signals:
  1. Mechanism certainty: max_k pi_k(x)
  2. Counterfactual stability score S_cf(x)
  3. Structural OOD shrinkage factor gamma_OOD(x)
  4. Expert latent direction agreement
  5. Multi-model directional sign concordance
Ensures corrections are only transported when supported by multiple concordant physical laws.
Outputs:
  results/stage75/STAGE75_CONFIDENCE.csv
  results/stage75/stage75_confidence_dev.npy
  results/stage75/stage75_confidence_bench.npy
  results/stage75/stage75_confidence_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd

def compute_unified_confidence(posteriors, s_cf, gamma_ood, exp_agree, e_mix, e_tail, e_inter):
    K = posteriors.shape[1]
    # 1. Mechanism certainty
    max_pi = np.max(posteriors, axis=1)
    mech_cert = np.clip((max_pi - 1.0/K) / (1.0 - 1.0/K + 1e-8), 0.0, 1.0)
    
    # 2. Sign concordance across the three independent models
    s_mix = np.sign(e_mix)
    s_tail = np.sign(e_tail)
    s_inter = np.sign(e_inter)
    
    # Concordance score: 1.0 if all agree, 0.6 if 2 agree or magnitudes small, 0.2 if conflict
    all_agree = (s_mix == s_tail) & (s_tail == s_inter)
    two_agree = ((s_mix == s_tail) | (s_mix == s_inter) | (s_tail == s_inter))
    small_mag = (np.abs(e_mix) < 0.04) | (np.abs(e_tail) < 0.04) | (np.abs(e_inter) < 0.04)
    
    sign_score = np.where(all_agree, 1.0, np.where(two_agree | small_mag, 0.65, 0.25))
    
    # 3. Unified multiplicative confidence score
    C = (mech_cert**0.4) * s_cf * gamma_ood * (0.35 + 0.65 * exp_agree) * sign_score
    return np.clip(C, 0.0, 1.0), mech_cert, sign_score

def main():
    print("=== Stage 75 - Step 11: Multi-Signal Mechanism Consensus & Confidence ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    # 1. Load Development Inputs
    post_dev = np.load("results/stage75/stage75_mech_posteriors_dev.npy")
    post_bench = np.load("results/stage75/stage75_mech_posteriors_bench.npy")
    
    df_cf_dev = pd.read_parquet("results/stage75/stage75_counterfactual_dev.parquet")
    df_cf_bench = pd.read_parquet("results/stage75/stage75_counterfactual_bench.parquet")
    s_cf_dev = df_cf_dev['counterfactual_stability_score'].values
    s_cf_bench = df_cf_bench['counterfactual_stability_score'].values
    
    d_ood_dev = np.load("results/stage75/stage75_ood_dev.npy")
    d_ood_bench = np.load("results/stage75/stage75_ood_bench.npy")
    gamma_dev = 1.0 / (1.0 + 0.2 * np.maximum(0.0, d_ood_dev - 1.0))
    gamma_bench = 1.0 / (1.0 + 0.2 * np.maximum(0.0, d_ood_bench - 1.0))
    
    # Expert agreement
    df_exp_bench = pd.read_csv("results/stage75/STAGE75_EXPERT_LATENT.csv")
    exp_agree_bench = df_exp_bench['expert_sign_agreement'].values
    # On dev, compute analogous expert agreement
    df_oof_exp = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    df_s73_oof = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    exp_cols = [c for c in df_oof_exp.columns if c.startswith('pred_') and c != 'pred_s66']
    delta_exp_dev = df_oof_exp[exp_cols].values - df_s73_oof['y_stage73'].values[:, None]
    cons_sign_dev = np.sign(np.mean(delta_exp_dev, axis=1))
    exp_agree_dev = np.mean(np.sign(delta_exp_dev) == cons_sign_dev[:, None], axis=1)
    
    # Model predictions
    df_mix_dev = pd.read_parquet("results/stage75/stage75_mech_mixture_dev.parquet")
    df_mix_bench = pd.read_parquet("results/stage75/stage75_mech_mixture_bench.parquet")
    e_mix_dev = df_mix_dev['e_mixture_pred'].values
    e_mix_bench = df_mix_bench['e_mixture_pred'].values
    
    df_tail_dev = pd.read_parquet("results/stage75/stage75_tail_specialists_dev.parquet")
    df_tail_bench = pd.read_parquet("results/stage75/stage75_tail_specialists_bench.parquet")
    e_tail_dev = df_tail_dev['combined_tail_pred'].values
    e_tail_bench = df_tail_bench['combined_tail_pred'].values
    
    e_inter_dev = np.load("results/stage75/stage75_interactions_dev.npy")
    e_inter_bench = np.load("results/stage75/stage75_interactions_bench.npy")
    
    # 2. Compute Unified Confidence
    C_dev, mech_cert_dev, sign_score_dev = compute_unified_confidence(
        post_dev, s_cf_dev, gamma_dev, exp_agree_dev, e_mix_dev, e_tail_dev, e_inter_dev
    )
    C_bench, mech_cert_bench, sign_score_bench = compute_unified_confidence(
        post_bench, s_cf_bench, gamma_bench, exp_agree_bench, e_mix_bench, e_tail_bench, e_inter_bench
    )
    
    np.save("results/stage75/stage75_confidence_dev.npy", C_dev)
    np.save("results/stage75/stage75_confidence_bench.npy", C_bench)
    
    # Confidence tiers
    def assign_tier(c):
        return np.where(c >= 0.50, "High_Confidence",
               np.where(c >= 0.25, "Medium_Confidence", "Low_Confidence"))
               
    tier_bench = assign_tier(C_bench)
    
    print("\n  Unified Mechanism Confidence Summary:")
    print(f"    Development Mean Confidence: {np.mean(C_dev):.4f}")
    print(f"    Benchmark Mean Confidence:   {np.mean(C_bench):.4f}")
    print(f"    Benchmark High Confidence:   {np.mean(tier_bench == 'High_Confidence')*100:.1f}%")
    print(f"    Benchmark Medium Confidence: {np.mean(tier_bench == 'Medium_Confidence')*100:.1f}%")
    print(f"    Benchmark Low Confidence:    {np.mean(tier_bench == 'Low_Confidence')*100:.1f}%")
    
    # 3. Save STAGE75_CONFIDENCE.csv for benchmark
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    df_conf_csv = pd.DataFrame({
        "mutation_id": [f"bench_{i}" for i in range(len(df_s73_bench))],
        "complex_id": df_s73_bench['complex_id'],
        "wild_type": df_s73_bench['wild_type'],
        "mutant": df_s73_bench['mutant'],
        "mechanism_certainty": mech_cert_bench,
        "counterfactual_stability": s_cf_bench,
        "ood_shrinkage": gamma_bench,
        "expert_agreement": exp_agree_bench,
        "sign_concordance": sign_score_bench,
        "unified_confidence_score": C_bench,
        "confidence_tier": tier_bench
    })
    out_csv = "results/stage75/STAGE75_CONFIDENCE.csv"
    df_conf_csv.to_csv(out_csv, index=False)
    print(f"  Saved STAGE75_CONFIDENCE.csv ({len(df_conf_csv)} rows)")
    
    metrics = {
        "dev_mean_confidence": float(np.mean(C_dev)),
        "bench_mean_confidence": float(np.mean(C_bench)),
        "high_confidence_pct": float(np.mean(tier_bench == 'High_Confidence')*100),
        "medium_confidence_pct": float(np.mean(tier_bench == 'Medium_Confidence')*100),
        "low_confidence_pct": float(np.mean(tier_bench == 'Low_Confidence')*100)
    }
    with open("results/stage75/stage75_confidence_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_confidence_metrics.json")

if __name__ == "__main__":
    main()

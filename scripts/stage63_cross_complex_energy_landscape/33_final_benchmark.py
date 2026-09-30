"""
Stage 63 - Script 33: Final Benchmark
Evaluates Stage 63 on the sealed 976-mutation benchmark exactly once:
applies the frozen cross-complex mutation landscape, ranking teachers,
graph diffusion, absolute calibration, and Candidate H adaptive trust gating,
comparing directly and strictly against the frozen Stage 62 baseline.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression, HuberRegressor, Ridge
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

def main():
    print("=== Stage 63 - Step 33: Final Benchmark (Single Sealed Evaluation) ===")
    
    # 1. Verify Governance
    config_path = "results/stage63/STAGE63_FROZEN_CONFIG.json"
    assert os.path.exists(config_path), f"Missing frozen config {config_path}"
    with open(config_path) as f:
        config = json.load(f)
    assert config["governance"]["BENCHMARK_ACCESS_ALLOWED"] is True, "Benchmark access not allowed!"
    
    # 2. Load Development Data and State
    dev_df = pd.read_parquet("results/stage63/stage63_aligned_dev.parquet")
    bench_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    s62_df = pd.read_csv("results/stage62/STAGE62_PREDICTIONS.csv")
    pairs_df = pd.read_csv("results/stage63/stage63_pairwise_training.csv")
    diff_df = pd.read_csv("results/stage63/stage63_graph_diffusion.csv")
    ood_dev = pd.read_csv("results/stage63/stage63_ood_scores.csv")
    
    y_true_dev = dev_df['y_true'].to_numpy(dtype=float)
    y_true_bench = s62_df['y_true'].to_numpy(dtype=float)
    y_s62_bench = s62_df['y_stage62'].to_numpy(dtype=float)
    N_bench = len(y_true_bench)
    
    # 3. Verify Baseline Exactly Matches Frozen Stage 62
    sst_bench = 1444.0118
    sse_62 = float(np.sum((y_true_bench - y_s62_bench) ** 2))
    r2_62 = 1.0 - (sse_62 / sst_bench)
    assert abs(sse_62 - 1031.0395) < 1e-3, f"Stage 62 SSE mismatch: {sse_62} vs 1031.0395"
    assert abs(r2_62 - 0.285990) < 1e-4, f"Stage 62 R2 mismatch: {r2_62} vs 0.285990"
    print(f"Verified Stage 62 Baseline:")
    print(f"  SSE_62 = {sse_62:.4f}")
    print(f"  R2_62  = {r2_62:.6f}")
    
    # 4. Feature Spaces
    phys_cols = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 
                 'delta_aromatic', 'blosum62_score', 'is_to_alanine', 'is_from_alanine',
                 'wt_sasa', 'mut_sasa', 'delta_sasa', 'min_dna_distance', 
                 'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil',
                 'total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts', 
                 'hb_total', 'delta_elec_energy', 'delta_vdw_energy']
                 
    scaler_phys = StandardScaler().fit(dev_df[phys_cols].values)
    X_dev_p = scaler_phys.transform(dev_df[phys_cols].values)
    X_bench_p = scaler_phys.transform(bench_pda[phys_cols].values)
    
    # 5. Ranking Teacher on Dev Cross-Complex Pairs
    print("Fitting cross-complex Bradley-Terry ranking teacher...")
    idx_i = pairs_df['node_i'].values
    idx_j = pairs_df['node_j'].values
    X_diff_tr = X_dev_p[idx_i] - X_dev_p[idx_j]
    y_pair_tr = pairs_df['rank_label'].values
    
    lr_bt = LogisticRegression(fit_intercept=False, C=0.1, max_iter=300, random_state=42)
    lr_bt.fit(X_diff_tr, y_pair_tr)
    
    # 6. Cross-Complex Mutation Distance Subspaces
    print("Computing cross-complex metric projections...")
    chem_cols = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 'delta_aromatic']
    geom_cols = ['wt_sasa', 'mut_sasa', 'delta_sasa', 'min_dna_distance']
    mech_cols = ['total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts', 'hb_total']
    inter_cols = ['delta_elec_energy', 'delta_vdw_energy']
    
    sc_c = StandardScaler().fit(dev_df[chem_cols].values)
    sc_g = StandardScaler().fit(dev_df[geom_cols].values)
    sc_m = StandardScaler().fit(dev_df[mech_cols].values)
    sc_in = StandardScaler().fit(dev_df[inter_cols].values)
    
    Dc = cdist(sc_c.transform(bench_pda[chem_cols].values), sc_c.transform(dev_df[chem_cols].values))
    Dg = cdist(sc_g.transform(bench_pda[geom_cols].values), sc_g.transform(dev_df[geom_cols].values))
    Dm = cdist(sc_m.transform(bench_pda[mech_cols].values), sc_m.transform(dev_df[mech_cols].values))
    Di = cdist(sc_in.transform(bench_pda[inter_cols].values), sc_in.transform(dev_df[inter_cols].values))
    
    Dc_dev = cdist(sc_c.transform(dev_df[chem_cols].values), sc_c.transform(dev_df[chem_cols].values))
    Dg_dev = cdist(sc_g.transform(dev_df[geom_cols].values), sc_g.transform(dev_df[geom_cols].values))
    Dm_dev = cdist(sc_m.transform(dev_df[mech_cols].values), sc_m.transform(dev_df[mech_cols].values))
    Di_dev = cdist(sc_in.transform(dev_df[inter_cols].values), sc_in.transform(dev_df[inter_cols].values))
    
    med_c = np.median(Dc_dev)
    med_g = np.median(Dg_dev)
    med_m = np.median(Dm_dev)
    mean_i = np.mean(Di_dev)
    
    wt_bench = np.asarray(s62_df['wild_type'].astype(str))
    mut_bench = np.asarray(s62_df['mutant'].astype(str))
    wt_dev = np.asarray(dev_df['wild_type'].astype(str))
    mut_dev = np.asarray(dev_df['mutant'].astype(str))
    
    same_mut = (wt_bench[:, None] == wt_dev[None, :]) & (mut_bench[:, None] == mut_dev[None, :])
    same_wt = (wt_bench[:, None] == wt_dev[None, :])
    D_trans = np.where(same_mut, 0.0, np.where(same_wt, 0.5, 1.0))
    
    D_bench_dev = (0.25 * (Dc / med_c) + 
                   0.20 * (Dg / med_g) + 
                   0.20 * (Dm / med_m) + 
                   0.15 * (Di / mean_i) + 
                   0.20 * D_trans)
                   
    # 7. Local Cross-Complex Landscape Interpolation (k = 50)
    k = 50
    knn_idx = np.argsort(D_bench_dev, axis=1)[:, :k]
    knn_dist = np.take_along_axis(D_bench_dev, knn_idx, axis=1)
    
    min_dist = np.min(knn_dist, axis=1, keepdims=True)
    weights = np.exp(-(knn_dist - min_dist))
    weights /= np.sum(weights, axis=1, keepdims=True)
    
    s_bench_diff = np.sum(weights * diff_df['S_diffused_opt'].values[knn_idx], axis=1)
    
    # 8. Absolute Calibration g(s, z)
    context_cols = ['contact_density', 'wt_sasa', 'blosum62_score', 'delta_volume', 'delta_charge']
    sc_z = StandardScaler().fit(dev_df[context_cols].values)
    Z_dev = sc_z.transform(dev_df[context_cols].values)
    Z_bench = sc_z.transform(bench_pda[context_cols].values)
    
    X_cal_dev = np.column_stack([diff_df['S_diffused_opt'].values, Z_dev])
    X_cal_bench = np.column_stack([s_bench_diff, Z_bench])
    
    hub = HuberRegressor(max_iter=300).fit(X_cal_dev, y_true_dev)
    y_cal_bench = hub.predict(X_cal_bench)
    
    # 9. 5-Expert Matrix & Sigma Disagreement on Benchmark
    exp_A = y_s62_bench
    exp_B = y_cal_bench
    rdg_res = Ridge(alpha=100.0, random_state=42).fit(X_dev_p, dev_df['e_62'].values)
    exp_C = y_s62_bench + np.clip(rdg_res.predict(X_bench_p), -0.15, 0.15)
    iso = IsotonicRegression(out_of_bounds='clip').fit(diff_df['S_diffused_opt'].values, y_true_dev)
    exp_D = iso.predict(s_bench_diff)
    rdg_cal = Ridge(alpha=10.0, random_state=42).fit(X_cal_dev, y_true_dev)
    exp_E = rdg_cal.predict(X_cal_bench)
    
    exp_mat = np.column_stack([exp_A, exp_B, exp_C, exp_D, exp_E])
    sigma_exp_bench = np.std(exp_mat, axis=1)
    
    # 10. OOD Composite Metric & Trust Tiers
    D_dev_med = np.median(Dc_dev)
    support_bench = np.sum(D_bench_dev < D_dev_med, axis=1)
    curv_bench = np.sum(weights * ((diff_df['S_diffused_opt'].values[knn_idx] - s_bench_diff[:, None]) ** 2), axis=1)
    
    min_sup, max_sup = float(np.min(ood_dev['support_density'])), float(np.max(ood_dev['support_density']))
    min_curv, max_curv = float(np.min(ood_dev['local_curvature'])), float(np.max(ood_dev['local_curvature']))
    min_sig, max_sig = float(np.min(ood_dev['sigma_experts'])), float(np.max(ood_dev['sigma_experts']))
    
    norm_sup_inv = 1.0 - np.clip((support_bench - min_sup) / (max_sup - min_sup + 1e-6), 0.0, 1.0)
    norm_curv = np.clip((curv_bench - min_curv) / (max_curv - min_curv + 1e-6), 0.0, 1.0)
    norm_sig = np.clip((sigma_exp_bench - min_sig) / (max_sig - min_sig + 1e-6), 0.0, 1.0)
    norm_cycle = 0.50
    
    composite_ood_bench = (0.30 * norm_sup_inv + 
                           0.25 * norm_sig + 
                           0.25 * norm_cycle + 
                           0.20 * norm_curv)
                           
    q33 = float(np.quantile(ood_dev['composite_ood_score'], 0.33))
    q75 = float(np.quantile(ood_dev['composite_ood_score'], 0.75))
    
    trust_tier_bench = np.where(composite_ood_bench <= q33, 'HIGH_TRUST',
                       np.where(composite_ood_bench <= q75, 'MODERATE_TRUST', 'OOD_ABSTAIN'))
                       
    print(f"\nBenchmark Trust Tier Classification (Dev thresholds: q33={q33:.4f}, q75={q75:.4f}):")
    tier_counts = pd.Series(trust_tier_bench).value_counts().to_dict()
    for t_name, count in tier_counts.items():
        print(f"  {t_name:15s}: {count:4d} / {N_bench} ({count/N_bench*100:5.1f}%)")
        
    # 11. Candidate H Adaptive Trust Blend
    blend_weights = np.where(trust_tier_bench == 'HIGH_TRUST', 0.15,
                    np.where(trust_tier_bench == 'MODERATE_TRUST', 0.08, 0.00))
                    
    raw_delta = y_cal_bench - y_s62_bench
    c_63_bench = np.clip(raw_delta * blend_weights, -0.150, 0.150)
    c_63_bench[trust_tier_bench == 'OOD_ABSTAIN'] = 0.0
    active_mask = (np.abs(c_63_bench) > 1e-4)
    c_63_bench[~active_mask] = 0.0
    y_stage63_bench = y_s62_bench + c_63_bench
    
    n_active = int(np.sum(active_mask))
    active_pct = float(n_active / N_bench * 100.0)
    
    # 12. Evaluate Metrics
    sse_63 = float(np.sum((y_true_bench - y_stage63_bench) ** 2))
    r2_63 = 1.0 - (sse_63 / sst_bench)
    delta_sse = sse_63 - sse_62
    delta_r2 = r2_63 - r2_62
    
    mae_62 = float(np.mean(np.abs(y_true_bench - y_s62_bench)))
    mae_63 = float(np.mean(np.abs(y_true_bench - y_stage63_bench)))
    
    rmse_62 = float(np.sqrt(np.mean((y_true_bench - y_s62_bench) ** 2)))
    rmse_63 = float(np.sqrt(np.mean((y_true_bench - y_stage63_bench) ** 2)))
    
    pearson_62 = float(np.corrcoef(y_s62_bench, y_true_bench)[0, 1])
    pearson_63 = float(np.corrcoef(y_stage63_bench, y_true_bench)[0, 1])
    
    # Complex-level breakdown
    s62_df['c_63'] = c_63_bench
    s62_df['y_stage63'] = y_stage63_bench
    
    comp_improved = 0
    comp_worsened = 0
    comp_neutral = 0
    
    for comp, grp in s62_df.groupby('complex_id'):
        c_sse_62 = np.sum((grp['y_true'] - grp['y_stage62']) ** 2)
        c_sse_63 = np.sum((grp['y_true'] - grp['y_stage63']) ** 2)
        diff = c_sse_63 - c_sse_62
        if diff < -1e-5:
            comp_improved += 1
        elif diff > 1e-5:
            comp_worsened += 1
        else:
            comp_neutral += 1
            
    status = "IMPROVED" if r2_63 > r2_62 else "NO_IMPROVEMENT"
    
    print("\n================ FINAL BENCHMARK RESULTS ================")
    print(f"  Stage 62 Baseline SSE: {sse_62:10.4f} | R2: {r2_62:8.6f}")
    print(f"  Stage 63 Final SSE:    {sse_63:10.4f} | R2: {r2_63:8.6f}")
    print(f"  Delta SSE:             {delta_sse:10.4f} | Delta R2: {delta_r2:8.6f}")
    print(f"  Active Coverage:       {n_active:5d} / {N_bench} ({active_pct:5.2f}%)")
    print(f"  MAE:                   {mae_62:.4f} -> {mae_63:.4f} (Delta: {mae_63 - mae_62:.4f})")
    print(f"  RMSE:                  {rmse_62:.4f} -> {rmse_63:.4f} (Delta: {rmse_63 - rmse_62:.4f})")
    print(f"  Pearson r:             {pearson_62:.4f} -> {pearson_63:.4f} (Delta: {pearson_63 - pearson_62:.4f})")
    print(f"  Complex Breakdown:     {comp_improved} Improved, {comp_neutral} Neutral, {comp_worsened} Worsened")
    print(f"  Final Status:          {status}")
    print("=========================================================\n")
    
    # 13. Save Predictions CSV
    pred_out_df = pd.DataFrame({
        'mutation_id': s62_df['mutation_id'] if 'mutation_id' in s62_df.columns else np.arange(N_bench),
        'complex_id': s62_df['complex_id'],
        'wild_type': s62_df['wild_type'],
        'mutant': s62_df['mutant'],
        'y_true': y_true_bench,
        'y_stage62': y_s62_bench,
        'c_63': c_63_bench,
        'y_stage63': y_stage63_bench,
        'is_active_63': active_mask.astype(int),
        'trust_tier': trust_tier_bench,
        'composite_ood_score': composite_ood_bench,
        'sigma_experts': sigma_exp_bench,
        'absolute_calibrated_est': y_cal_bench
    })
    pred_out_path = "results/stage63/STAGE63_PREDICTIONS.csv"
    pred_out_df.to_csv(pred_out_path, index=False)
    print(f"Saved final predictions to {pred_out_path} ({pred_out_df.shape})")
    
    # 14. Save Result JSON & TXT
    result_dict = {
        "stage": 63,
        "baseline_model": "Stage 62",
        "status": status,
        "metrics": {
            "baseline_sse": sse_62,
            "baseline_r2": r2_62,
            "stage63_sse": sse_63,
            "stage63_r2": r2_63,
            "delta_sse": delta_sse,
            "delta_r2": delta_r2,
            "baseline_mae": mae_62,
            "stage63_mae": mae_63,
            "baseline_rmse": rmse_62,
            "stage63_rmse": rmse_63,
            "baseline_pearson": pearson_62,
            "stage63_pearson": pearson_63,
            "active_mutations": n_active,
            "active_percentage": active_pct,
            "total_benchmark_mutations": N_bench
        },
        "complex_summary": {
            "improved": comp_improved,
            "neutral": comp_neutral,
            "worsened": comp_worsened,
            "total_complexes": s62_df['complex_id'].nunique()
        },
        "governance": {
            "config_hash": config["config_hash_sha256"],
            "benchmark_evaluated_once": True
        }
    }
    
    json_path = "results/stage63/STAGE63_RESULT.json"
    with open(json_path, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"Saved result JSON to {json_path}")
    
    txt_path = "results/stage63/STAGE63_RESULT.txt"
    with open(txt_path, "w") as f:
        f.write(f"Stage 63 Benchmark Result: {status}\n")
        f.write(f"Baseline (Stage 62): SSE={sse_62:.4f}, R2={r2_62:.6f}\n")
        f.write(f"Stage 63:            SSE={sse_63:.4f}, R2={r2_63:.6f}\n")
        f.write(f"Delta:               SSE={delta_sse:+.4f}, R2={delta_r2:+.6f}\n")
        f.write(f"Active Mutations:    {n_active}/{N_bench} ({active_pct:.2f}%)\n")
        f.write(f"Complexes:           {comp_improved} Improved, {comp_neutral} Neutral, {comp_worsened} Worsened\n")
    print(f"Saved result summary TXT to {txt_path}")

if __name__ == "__main__":
    main()

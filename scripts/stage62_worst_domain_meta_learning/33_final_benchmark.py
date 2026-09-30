"""
Stage 62 - Script 33: Final Benchmark
Evaluates Stage 62 on the sealed 976-mutation benchmark exactly once:
applies frozen expert family, gating, and safety policy,
and compares directly against Stage 59 immutable baseline.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize

def main():
    print("=== Stage 62 - Step 33: Final Benchmark (Single Sealed Evaluation) ===")
    
    # 1. Verify Governance
    config_path = "results/stage62/STAGE62_FROZEN_CONFIG.json"
    assert os.path.exists(config_path), f"Missing frozen config {config_path}"
    with open(config_path) as f:
        config = json.load(f)
    assert config["governance"]["BENCHMARK_ACCESS_ALLOWED"] is True, "Benchmark access not allowed!"
    
    # 2. Load Dev Data & Targets to Fit Full Champions
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    dom_df = pd.read_parquet("results/stage62/stage62_pseudo_domains.parquet")
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    feats_bench = np.load("results/stage62/expert_features_bench.npz")
    
    y_res = dev_df['e_59'].values
    domains = dom_df['domain_kmeans_64'].values
    
    # Fit 8 ERM experts on full development set
    expert_keys = ['XA', 'XB', 'XC', 'XD', 'XE', 'XF', 'XG', 'XH']
    expert_names = ['expA_chem', 'expB_struct', 'expC_mut', 'expD_interact', 
                    'expE_source', 'expF_backgrd', 'expG_relat', 'expH_lowdim']
                    
    bench_preds_erm = {}
    dev_preds_erm = {}
    for key, name in zip(expert_keys, expert_names):
        X_tr = feats_dev[key]
        X_te = feats_bench[key]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        
        m = Ridge(alpha=20.0, random_state=42).fit(X_tr_s, y_res)
        dev_preds_erm[name] = m.predict(X_tr_s)
        bench_preds_erm[name] = m.predict(X_te_s)
        
    # Fit IRM champion
    X_irm_tr = np.column_stack([feats_dev['XA'], feats_dev['XH']])
    X_irm_te = np.column_stack([feats_bench['XA'], feats_bench['XH']])
    scaler_irm = StandardScaler()
    X_irm_tr_s = scaler_irm.fit_transform(X_irm_tr)
    X_irm_te_s = scaler_irm.transform(X_irm_te)
    
    # Vectorized IRM
    unique_domains = np.unique(domains)
    D = len(unique_domains)
    N = len(y_res)
    M = np.zeros((D, N))
    for idx_d, d in enumerate(unique_domains):
        idx = np.where(domains == d)[0]
        if len(idx) > 0:
            M[idx_d, idx] = 1.0 / len(idx)
            
    def irm_obj(w):
        p = X_irm_tr_s @ w
        e = y_res - p
        g = M @ (e * p)
        return np.mean(e ** 2) + 0.05 * np.sum(w ** 2) + 0.10 * np.sum(g ** 2)
        
    res_irm = minimize(irm_obj, np.zeros(X_irm_tr_s.shape[1]), method='L-BFGS-B', options={'maxiter': 60})
    w_irm = res_irm.x
    dev_preds_irm = X_irm_tr_s @ w_irm
    bench_preds_irm_val = X_irm_te_s @ w_irm
    
    # Fit GroupDRO champion
    q = np.ones(D) / D
    w_dro = np.zeros(X_irm_tr_s.shape[1])
    for _ in range(25):
        sw = M.T @ q
        XtW = X_irm_tr_s.T * sw
        A = XtW @ X_irm_tr_s + 1.0 * np.eye(X_irm_tr_s.shape[1])
        b = XtW @ y_res
        w_dro = np.linalg.solve(A, b)
        err = y_res - X_irm_tr_s @ w_dro
        L_d = M @ (err ** 2)
        q = q * np.exp(0.50 * (L_d - np.max(L_d)))
        q /= np.sum(q)
    dev_preds_dro = X_irm_tr_s @ w_dro
    bench_preds_dro = X_irm_te_s @ w_dro
    
    # Fit Reptile Meta champion
    np.random.seed(42)
    theta_meta = np.zeros(X_irm_tr_s.shape[1])
    for _ in range(300):
        d = np.random.choice(unique_domains)
        idx = np.where(domains == d)[0]
        if len(idx) < 3:
            continue
        Xd = X_irm_tr_s[idx]
        yd = y_res[idx]
        theta_d = np.linalg.solve(Xd.T @ Xd + 5.0 * np.eye(X_irm_tr_s.shape[1]), Xd.T @ yd)
        theta_meta = theta_meta + 0.02 * (theta_d - theta_meta)
    dev_preds_meta = X_irm_tr_s @ theta_meta
    bench_preds_meta = X_irm_te_s @ theta_meta
    
    # Invariant Representation champion
    inv_npz = np.load("results/stage62/stage62_invariant_embeddings.npz")
    Z_tr = inv_npz['Z_dev']
    Z_te = inv_npz['Z_bench']
    m_inv = Ridge(alpha=15.0, random_state=42).fit(Z_tr, y_res)
    dev_preds_inv = m_inv.predict(Z_tr)
    bench_preds_inv = m_inv.predict(Z_te)
    
    # Combine 12 experts for dev and bench
    dev_matrix = np.column_stack([dev_preds_erm[n] for n in expert_names] + 
                                 [dev_preds_irm, dev_preds_dro, dev_preds_meta, dev_preds_inv])
    bench_matrix = np.column_stack([bench_preds_erm[n] for n in expert_names] + 
                                   [bench_preds_irm_val, bench_preds_dro, bench_preds_meta, bench_preds_inv])
    K = dev_matrix.shape[1]
    
    # Expert gate weights from dev domain stability
    domain_vars = []
    for k in range(K):
        d_mses = []
        for d in np.unique(domains):
            mask = (domains == d)
            if np.sum(mask) >= 3:
                d_mses.append(np.mean((y_res[mask] - dev_matrix[mask, k]) ** 2))
        domain_vars.append(np.var(d_mses))
    inv_d_var = 1.0 / (np.array(domain_vars) + 1e-4)
    base_weights = inv_d_var / np.sum(inv_d_var)
    
    # Gate on Benchmark
    N_bench = len(bench_matrix)
    mean_preds_bench = np.mean(bench_matrix, axis=1)
    sigma_bench = np.std(bench_matrix, axis=1)
    signs_bench = np.sign(bench_matrix)
    consensus_bench = np.mean(signs_bench == np.sign(mean_preds_bench)[:, None], axis=1)
    
    gated_preds_bench = np.zeros(N_bench)
    for i in range(N_bench):
        p_i = bench_matrix[i]
        diff = (p_i - mean_preds_bench[i]) ** 2
        w_i = base_weights * np.exp(-0.5 * diff / (sigma_bench[i] ** 2 + 1e-4))
        w_i = w_i / (np.sum(w_i) + 1e-8)
        attenuation = np.exp(-sigma_bench[i] / 0.5) * (consensus_bench[i] ** 2)
        gated_preds_bench[i] = np.sum(w_i * p_i) * attenuation
        
    # Dev safety threshold for top 10% coverage
    dev_mean_p = np.mean(dev_matrix, axis=1)
    dev_sigma = np.std(dev_matrix, axis=1)
    dev_consensus = np.mean(np.sign(dev_matrix) == np.sign(dev_mean_p)[:, None], axis=1)
    dev_gated = np.zeros(N)
    for i in range(N):
        p_i = dev_matrix[i]
        diff = (p_i - dev_mean_p[i]) ** 2
        w_i = base_weights * np.exp(-0.5 * diff / (dev_sigma[i] ** 2 + 1e-4))
        w_i = w_i / (np.sum(w_i) + 1e-8)
        dev_gated[i] = np.sum(w_i * p_i) * (np.exp(-dev_sigma[i] / 0.5) * (dev_consensus[i] ** 2))
        
    safety_score_dev = (dev_gated ** 2) / (dev_sigma + 1e-3)
    tau_active = np.quantile(safety_score_dev, 0.90)  # Top 10%
    
    # Benchmark safety score & active mask
    safety_score_bench = (gated_preds_bench ** 2) / (sigma_bench + 1e-3)
    bench_active_mask = (safety_score_bench >= tau_active)
    
    c_62_bench = np.zeros(N_bench)
    c_62_bench[bench_active_mask] = np.clip(gated_preds_bench[bench_active_mask], -0.150, 0.150)
    
    # 3. Load Stage 59 Benchmark Predictions
    s59_path = "results/stage59/STAGE59_PREDICTIONS.csv"
    df_s59 = pd.read_csv(s59_path)
    
    y_true = df_s59['y_true'].values
    y_stage59 = df_s59['y_stage59'].values
    y_stage62 = y_stage59 + c_62_bench
    
    # Metrics
    sst = 1444.0118
    sse_59 = float(np.sum((y_true - y_stage59) ** 2))
    sse_62 = float(np.sum((y_true - y_stage62) ** 2))
    delta_sse = sse_62 - sse_59
    
    r2_59 = 1.0 - (sse_59 / sst)
    r2_62 = 1.0 - (sse_62 / sst)
    delta_r2 = r2_62 - r2_59
    
    mae_59 = float(np.mean(np.abs(y_true - y_stage59)))
    mae_62 = float(np.mean(np.abs(y_true - y_stage62)))
    
    rmse_59 = float(np.sqrt(np.mean((y_true - y_stage59) ** 2)))
    rmse_62 = float(np.sqrt(np.mean((y_true - y_stage62) ** 2)))
    
    pearson_59 = float(np.corrcoef(y_stage59, y_true)[0, 1])
    pearson_62 = float(np.corrcoef(y_stage62, y_true)[0, 1])
    
    n_active = int(np.sum(bench_active_mask))
    active_pct = float(n_active / N_bench * 100.0)
    
    # Complex-level breakdown
    df_s59['c_62'] = c_62_bench
    df_s59['y_stage62'] = y_stage62
    
    comp_improved = 0
    comp_worsened = 0
    comp_neutral = 0
    
    for comp, grp in df_s59.groupby('complex_id'):
        sse_comp_59 = np.sum((grp['y_true'] - grp['y_stage59']) ** 2)
        sse_comp_62 = np.sum((grp['y_true'] - grp['y_stage62']) ** 2)
        diff = sse_comp_62 - sse_comp_59
        if diff < -1e-5:
            comp_improved += 1
        elif diff > 1e-5:
            comp_worsened += 1
        else:
            comp_neutral += 1
            
    print("\n================ FINAL BENCHMARK RESULTS ================")
    print(f"  Stage 59 SSE: {sse_59:10.4f} | R2: {r2_59:8.6f}")
    print(f"  Stage 62 SSE: {sse_62:10.4f} | R2: {r2_62:8.6f}")
    print(f"  Delta SSE:    {delta_sse:10.4f} | Delta R2: {delta_r2:8.6f}")
    print(f"  Active:       {n_active:5d} / {N_bench} ({active_pct:5.2f}%)")
    print(f"  MAE:          {mae_59:.4f} -> {mae_62:.4f} (Delta: {mae_62 - mae_59:.4f})")
    print(f"  RMSE:         {rmse_59:.4f} -> {rmse_62:.4f} (Delta: {rmse_62 - rmse_59:.4f})")
    print(f"  Pearson r:    {pearson_59:.4f} -> {pearson_62:.4f} (Delta: {pearson_62 - pearson_59:.4f})")
    print(f"  Complexes:    {comp_improved} Improved, {comp_neutral} Neutral, {comp_worsened} Worsened")
    print("=========================================================\n")
    
    status = "IMPROVED" if r2_62 > r2_59 else "NO_IMPROVEMENT"
    
    # Save Predictions CSV
    pred_out_df = pd.DataFrame({
        'mutation_id': df_s59['mutation_id'],
        'complex_id': df_s59['complex_id'],
        'wild_type': df_s59['wild_type'],
        'mutant': df_s59['mutant'],
        'y_true': y_true,
        'y_stage59': y_stage59,
        'c_62': c_62_bench,
        'y_stage62': y_stage62,
        'is_active_62': bench_active_mask.astype(int),
        'expert_disagreement': sigma_bench,
        'directional_consensus': consensus_bench,
        'safety_score': safety_score_bench
    })
    pred_path = "results/stage62/STAGE62_PREDICTIONS.csv"
    pred_out_df.to_csv(pred_path, index=False)
    print(f"Saved benchmark predictions to {pred_path}")
    
    # Save Result JSON
    result_dict = {
        "stage": 62,
        "status": status,
        "N": N_bench,
        "unseen_complexes": df_s59['complex_id'].nunique(),
        "SST": sst,
        "stage59": {
            "R2": r2_59,
            "SSE": sse_59,
            "MAE": mae_59,
            "RMSE": rmse_59,
            "pearson_r": pearson_59
        },
        "stage62": {
            "R2": r2_62,
            "SSE": sse_62,
            "MAE": mae_62,
            "RMSE": rmse_62,
            "pearson_r": pearson_62,
            "active_mutations": n_active,
            "active_pct": active_pct
        },
        "comparison": {
            "delta_R2": delta_r2,
            "delta_SSE": delta_sse,
            "delta_MAE": mae_62 - mae_59,
            "delta_RMSE": rmse_62 - rmse_59,
            "delta_pearson": pearson_62 - pearson_59,
            "complexes_improved": comp_improved,
            "complexes_neutral": comp_neutral,
            "complexes_worsened": comp_worsened
        }
    }
    
    json_path = "results/stage62/STAGE62_RESULT.json"
    with open(json_path, "w") as f:
        json.dump(result_dict, f, indent=2)
    print(f"Saved benchmark results JSON to {json_path}")
    
    # Save Result TXT
    txt_path = "results/stage62/STAGE62_RESULT.txt"
    with open(txt_path, "w") as f:
        f.write(f"STAGE 62 BENCHMARK RESULT: {status}\n")
        f.write(f"Stage 59: R2 = {r2_59:.6f}, SSE = {sse_59:.4f}, MAE = {mae_59:.4f}, RMSE = {rmse_59:.4f}, r = {pearson_59:.4f}\n")
        f.write(f"Stage 62: R2 = {r2_62:.6f}, SSE = {sse_62:.4f}, MAE = {mae_62:.4f}, RMSE = {rmse_62:.4f}, r = {pearson_62:.4f}\n")
        f.write(f"Delta: Delta R2 = {delta_r2:+.6f}, Delta SSE = {delta_sse:+.4f}\n")
        f.write(f"Active Mutations: {n_active} / {N_bench} ({active_pct:.2f}%)\n")
        f.write(f"Complexes: {comp_improved} improved, {comp_neutral} neutral, {comp_worsened} worsened\n")
    print(f"Saved benchmark summary TXT to {txt_path}")

if __name__ == "__main__":
    main()

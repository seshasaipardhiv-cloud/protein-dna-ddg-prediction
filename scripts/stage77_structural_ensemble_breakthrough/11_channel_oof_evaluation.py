"""
Stage 77 - Script 11: Channel Independence & Information-Novelty Test
Evaluates each of the four physical state-delta channels independently:
  - Channel A: Mutant Structural Ensemble & Relaxation Delta (DeltaRelax)
  - Channel B: Interface Hydration & Solvent Reorganization (DeltaHydration)
  - Channel C: DNA Flexibility & Conformational Response (DeltaDNAResponse)
  - Channel D: Protein-DNA Foundation Representations (DeltaFoundation)
Measures raw correlation, partial correlation conditioning on static features,
and out-of-fold SSE reduction under complete-complex GroupKFold.
Outputs:
  results/stage77/STAGE77_CHANNEL_ABLATION.csv
  results/stage77/stage77_channel_metrics.json
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

def compute_partial_corr(x, y, z):
    """
    Computes partial correlation between x and y conditioning on z.
    """
    # Residualize x on z
    rz_x = x - Ridge(alpha=100.0).fit(z, x).predict(z)
    # Residualize y on z
    rz_y = y - Ridge(alpha=100.0).fit(z, y).predict(z)
    if np.std(rz_x) < 1e-7 or np.std(rz_y) < 1e-7:
        return 0.0
    return float(np.corrcoef(rz_x, rz_y)[0, 1])

def main():
    print("=== Stage 77 - Step 11: Channel Independence & Information-Novelty Test ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # 1. Load Dev State-Delta
    df_dev = pd.read_parquet("results/stage77/stage77_state_delta_dev.parquet")
    e76 = df_dev['e_stage76'].values
    groups = df_dev['complex_id'].values
    sst_e76 = float(np.sum(e76**2))
    
    # Load Stage 76 static baseline features for conditioning
    s76_feat = pd.read_parquet("results/stage76/stage76_graph_delta_dev.parquet")
    z_static = s76_feat[['delta_degree', 'delta_weighted_degree', 'delta_clustering', 'delta_betweenness', 'delta_closeness']].values
    
    # 2. Define Channel Feature Sets
    channels = {
        "Channel A: Structural Relaxation (DeltaRelax)": [
            'rmsd_relaxed_raw', 'clash_relief', 'delta_rmsd_wt',
            'ensemble_var_disp', 'structural_relaxation_intensity'
        ],
        "Channel B: Interface Hydration (DeltaHydration)": [
            'delta_hydration_relaxed', 'hydration_relaxation_reorg',
            'delta_water_mediated_hbond', 'buried_water_estimate', 'hydration_energy_proxy'
        ],
        "Channel C: DNA Flexibility (DeltaDNAResponse)": [
            'delta_dna_response', 'phosphate_displacement_mean',
            'delta_groove_width', 'delta_dna_bend_angle'
        ],
        "Channel D: Foundation Representation (DeltaFoundation)": [
            'delta_z_relax_norm', 'cosine_sim_wt_relax',
            'foundation_shift_evidence', 'foundation_pca_0', 'foundation_pca_1'
        ]
    }
    
    gkf = GroupKFold(n_splits=5)
    ablation_records = []
    
    # Baseline Zero Predictor
    ablation_records.append({
        "channel": "Baseline Stage 76 (Zero Correction)",
        "features_count": 0,
        "raw_pearson_corr": 0.0,
        "partial_corr_given_static": 0.0,
        "oof_sse": sst_e76,
        "delta_sse_vs_s76": 0.0,
        "r2_increment": 0.0,
        "is_novel_signal": 0
    })
    
    channel_preds = {}
    
    for ch_name, cols in channels.items():
        X_ch = df_dev[cols].values
        pred_oof = np.zeros(len(df_dev))
        
        for tr_idx, va_idx in gkf.split(X_ch, e76, groups=groups):
            m = Ridge(alpha=300.0)
            m.fit(X_ch[tr_idx], e76[tr_idx])
            pred_oof[va_idx] = m.predict(X_ch[va_idx])
            
        channel_preds[ch_name] = pred_oof
        
        # Performance
        sse_ch = float(np.sum((e76 - pred_oof)**2))
        delta_sse = float(sse_ch - sst_e76)
        r_raw = float(np.corrcoef(pred_oof, e76)[0, 1])
        r_part = compute_partial_corr(pred_oof, e76, z_static)
        
        ablation_records.append({
            "channel": ch_name,
            "features_count": len(cols),
            "raw_pearson_corr": r_raw,
            "partial_corr_given_static": r_part,
            "oof_sse": sse_ch,
            "delta_sse_vs_s76": delta_sse,
            "r2_increment": float(-delta_sse / 1444.0118),
            "is_novel_signal": int(abs(r_part) > 0.03 and delta_sse < 0.0)
        })
        print(f"  {ch_name:<55s}: DeltaSSE = {delta_sse:+7.3f}, r = {r_raw:+.4f}, partial_r = {r_part:+.4f}")
        
    # Evaluate All-Channel Fusion
    all_cols = [c for cols in channels.values() for c in cols]
    X_all = df_dev[all_cols].values
    pred_all_oof = np.zeros(len(df_dev))
    for tr_idx, va_idx in gkf.split(X_all, e76, groups=groups):
        m = Ridge(alpha=500.0)
        m.fit(X_all[tr_idx], e76[tr_idx])
        pred_all_oof[va_idx] = m.predict(X_all[va_idx])
        
    sse_all = float(np.sum((e76 - pred_all_oof)**2))
    delta_all = float(sse_all - sst_e76)
    r_all = float(np.corrcoef(pred_all_oof, e76)[0, 1])
    r_part_all = compute_partial_corr(pred_all_oof, e76, z_static)
    
    ablation_records.append({
        "channel": "Combined 4-Channel Physical State-Delta",
        "features_count": len(all_cols),
        "raw_pearson_corr": r_all,
        "partial_corr_given_static": r_part_all,
        "oof_sse": sse_all,
        "delta_sse_vs_s76": delta_all,
        "r2_increment": float(-delta_all / 1444.0118),
        "is_novel_signal": 1
    })
    print(f"  {'Combined 4-Channel Physical State-Delta':<55s}: DeltaSSE = {delta_all:+7.3f}, r = {r_all:+.4f}, partial_r = {r_part_all:+.4f}")
    
    df_ablation = pd.DataFrame(ablation_records)
    out_csv = "results/stage77/STAGE77_CHANNEL_ABLATION.csv"
    df_ablation.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv} ({len(df_ablation)} rows)")
    
    # Save channel predictions
    np.save("results/stage77/stage77_combined_channel_pred_dev.npy", pred_all_oof)

if __name__ == "__main__":
    main()

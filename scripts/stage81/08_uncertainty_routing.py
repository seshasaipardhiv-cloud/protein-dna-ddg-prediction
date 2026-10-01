"""
Stage 81 - Script 08: Uncertainty-Based Specialist Routing
Implements a conservative error-based routing architecture:
  - Expert 1 (Core): Robust Huber Median model for normal/core mutations
  - Expert 2 (Subgroup Calibration): Physical subgroup bias offset for high-confidence chemical shifts
  - Expert 3 (Tail): Shrunk extreme tail correction for high-confidence tail events
Router is strictly conservative: when uncertainty index u(x) >= 0.6, it defers to the Core Expert.
Outputs:
  results/stage81/STAGE81_ROUTED_PREDICTIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 81 - Step 08: Uncertainty-Based Specialist Routing ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Components
    df_med = pd.read_csv("results/stage81/STAGE81_CONDITIONAL_MEAN_MEDIAN.csv")
    df_shrunk = pd.read_csv("results/stage81/STAGE81_TAIL_SHRINKAGE.csv")
    df_tail_prob = pd.read_csv("results/stage81/STAGE81_TAIL_PROBABILITY.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_bias = pd.read_csv("results/stage81/STAGE81_BIAS_DECOMPOSITION.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    # Map inputs
    df = df_dyn[['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant', 'mutation_type', 'is_locked_dev']].copy()
    
    med_map = dict(zip(df_med['mutation_key'], df_med['pred_median']))
    shrunk_map = dict(zip(df_shrunk['mutation_key'], df_shrunk['shrunk_tail_correction']))
    conf_map = dict(zip(df_tail_prob['mutation_key'], df_tail_prob['tail_confidence']))
    unc_map = dict(zip(df_unc['mutation_key'], df_unc['uncertainty_index_u']))
    sigma_map = dict(zip(df_unc['mutation_key'], df_unc['sigma_total']))
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    
    df['pred_core'] = df['mutation_key'].map(med_map)
    df['shrunk_tail_corr'] = df['mutation_key'].map(shrunk_map)
    df['tail_confidence'] = df['mutation_key'].map(conf_map)
    df['uncertainty_index_u'] = df['mutation_key'].map(unc_map)
    df['sigma_total'] = df['mutation_key'].map(sigma_map)
    df['y_target'] = df['mutation_key'].map(target_map)
    
    # Map Subgroup Bias Offsets
    sub_bias_dict = {}
    for _, r in df_bias.iterrows():
        sub_bias_dict[r['subgroup']] = float(r['learned_bias_offset'])
        
    def classify_sub(w, m, mtype):
        w = str(w).upper()
        m = str(m).upper()
        if mtype == 'dna':
            if ('AT' in w and 'GC' in m) or ('GC' in w and 'AT' in m):
                return "DNA_AT_GC_Transition"
            return "DNA_General"
        pos_aa = set(['R', 'K', 'H'])
        neg_aa = set(['D', 'E'])
        hydro_aa = set(['A', 'V', 'I', 'L', 'M', 'F', 'W', 'P'])
        polar_aa = set(['S', 'T', 'N', 'Q', 'C', 'Y'])
        w_ch = 1 if w in pos_aa else (-1 if w in neg_aa else 0)
        m_ch = 1 if m in pos_aa else (-1 if m in neg_aa else 0)
        if m == 'A' and w != 'A': return "Alanine_Scan"
        if w_ch != 0 and m_ch == 0: return "Charged_to_Neutral"
        if w_ch == 0 and m_ch != 0: return "Neutral_to_Charged"
        if w_ch != 0 and m_ch != 0 and w_ch != m_ch: return "Charge_Reversal"
        if w in hydro_aa and m in polar_aa: return "Hydrophobic_to_Polar"
        if w in polar_aa and m in hydro_aa: return "Polar_to_Hydrophobic"
        if w in ['F', 'Y', 'W']: return "Aromatic_Disruption"
        return "Standard_Substitution"
        
    sub_classes = [
        classify_sub(r['wild_type'], r['mutant'], r['mutation_type'])
        for _, r in df.iterrows()
    ]
    df['sub_class'] = sub_classes
    df['subgroup_bias_offset'] = [sub_bias_dict.get(sc, 0.0) for sc in sub_classes]
    
    # Conservative Specialist Routing Logic
    routed_preds = []
    assigned_expert = []
    
    for idx, r in df.iterrows():
        u = float(r['uncertainty_index_u'])
        tail_c = float(r['tail_confidence'])
        core_p = float(r['pred_core'])
        tail_c_val = float(r['shrunk_tail_corr'])
        bias_val = float(r['subgroup_bias_offset'])
        
        # Rule 1: High Uncertainty -> Defer to Core Expert
        if u >= 0.60:
            final_p = core_p
            exp_id = "Expert_1_Core_Conservative"
        # Rule 2: Low-to-moderate uncertainty + High tail confidence -> Activate Shrunk Tail Expert
        elif tail_c >= 0.10:
            final_p = core_p + tail_c_val + 0.5 * bias_val
            exp_id = "Expert_3_Extreme_Tail"
        # Rule 3: Low uncertainty + High-confidence subgroup bias -> Calibrated Expert
        elif u < 0.45 and abs(bias_val) > 0.05:
            final_p = core_p + bias_val
            exp_id = "Expert_2_Subgroup_Calibrated"
        else:
            final_p = core_p
            exp_id = "Expert_1_Core_Standard"
            
        routed_preds.append(final_p)
        assigned_expert.append(exp_id)
        
    df['pred_routed_stage81'] = routed_preds
    df['assigned_expert'] = assigned_expert
    
    # Evaluate on Locked Dev Cohort (50 complexes, 295 mutations)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    df_dev_locked = df[dev_locked_mask].copy()
    
    y_dev = df_dev_locked['y_target'].values
    sst_dev = float(np.sum((y_dev - np.mean(y_dev)) ** 2))
    
    # Metrics
    sse_core = float(np.sum((y_dev - df_dev_locked['pred_core'].values) ** 2))
    mae_core = float(mean_absolute_error(y_dev, df_dev_locked['pred_core'].values))
    rmse_core = float(np.sqrt(mean_squared_error(y_dev, df_dev_locked['pred_core'].values)))
    
    sse_routed = float(np.sum((y_dev - df_dev_locked['pred_routed_stage81'].values) ** 2))
    mae_routed = float(mean_absolute_error(y_dev, df_dev_locked['pred_routed_stage81'].values))
    rmse_routed = float(np.sqrt(mean_squared_error(y_dev, df_dev_locked['pred_routed_stage81'].values)))
    r2_routed = float(1.0 - sse_routed / sst_dev)
    
    print("\n  " + "="*80)
    print("  SPECIALIST ROUTING EVALUATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*80)
    print(f"    Core Model (Expert 1 Only): SSE={sse_core:8.2f} | MAE={mae_core:6.4f} | RMSE={rmse_core:6.4f}")
    print(f"    Stage 81 Routed Model:     SSE={sse_routed:8.2f} | MAE={mae_routed:6.4f} | RMSE={rmse_routed:6.4f} | Dev R2={r2_routed:.4f}")
    print("  " + "-"*80)
    print("  Routing Assignment Distribution (Locked Dev):")
    print(df_dev_locked['assigned_expert'].value_counts())
    print("  " + "="*80 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'pred_core', 'subgroup_bias_offset',
        'shrunk_tail_corr', 'pred_routed_stage81', 'assigned_expert'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage81/STAGE81_ROUTED_PREDICTIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Routed Predictions -> {out_csv}")

if __name__ == "__main__":
    main()

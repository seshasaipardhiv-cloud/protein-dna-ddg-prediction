"""
Stage 93 — Step 4: Mechanism-Specific Residual Mixture (Model D)
================================================================
Implements the biologically grounded Mixture-of-Mechanism-Experts:
  e_hat = sum_k P_k(x) * f_k(x)
Where k in:
  1. Base Readout (direct base contact, base-specific H-bond loss)
  2. Phosphate & Electrostatics (polyanion field, salt bridge destruction, charge delta)
  3. Packing / Cavity Creation (buried volume loss, hydrophobic core truncation)
  4. Steric Disruption (bulk increase in crowded interface pocket)
  5. Structural Coupling (secondary structure turn/helix disruption, SASA coupling)

Strictly trained inside each GroupKFold training fold to prevent target or gating leakage.
Outputs:
  results/stage93/STAGE93_MODEL_COMPARISON.csv (updated with Model D)
  results/stage93/STAGE93_OOF_PREDICTIONS.csv (updated with Model D)
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def evaluate_predictions(y_true, y_pred, baseline_sse=1281.9364, sst=1490.0064):
    res = y_true - y_pred
    sse = float(np.sum(res**2))
    r2 = float(1.0 - sse / sst)
    rmse = float(np.sqrt(np.mean(res**2)))
    mae = float(np.mean(np.abs(res)))
    pr, _ = pearsonr(y_true, y_pred)
    sr, _ = spearmanr(y_true, y_pred)
    dsse = float(sse - baseline_sse)
    dr2 = float(r2 - (1.0 - baseline_sse / sst))
    return {
        'SSE': sse,
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae,
        'Pearson_r': pr,
        'Spearman_rho': sr,
        'Delta_SSE': dsse,
        'Delta_R2': dr2
    }

# Mechanism-specific feature partitions
MECHANISM_FEATURES = {
    'mech_base_readout': [
        'min_base_dist', 'dna_heavy_within_3A', 'dna_heavy_within_3_5A',
        'dna_heavy_within_4A', 'dna_heavy_within_5A', 'n_contacted_bases',
        'contact_count_A', 'contact_count_T', 'contact_count_G', 'contact_count_C',
        'is_direct_base_contact', 'base_hbond_loss_proxy', 'net_donor_loss', 'net_acceptor_loss'
    ],
    'mech_phosphate_electrostatic': [
        'min_phosphate_dist', 'n_contacted_phosphates', 'is_phosphate_contact',
        'debye_huckel_dna_field', 'delta_elec_dna_field', 'n_phosphates_within_6A',
        'local_prot_pos_score', 'local_prot_neg_score', 'is_salt_bridge_destruction',
        'is_polyanion_insertion', 'delta_charge'
    ],
    'mech_packing_cavity': [
        'delta_volume', 'abs_delta_volume', 'burial_frac', 'buried_volume_loss',
        'volume_loss_x_burial', 'severe_truncation_flag', 'wt_sasa', 'mut_sasa'
    ],
    'mech_steric_disruption': [
        'delta_volume', 'bulk_increase_in_core', 'bulk_increase_facing_dna',
        'close_contact_crowding', 'dna_heavy_within_3A', 'burial_frac'
    ],
    'mech_structural_coupling': [
        'is_hth_turn_disruption', 'is_proline_helix_kink', 'structural_coupling_score',
        'delta_sasa', 'wt_sasa', 'burial_frac', 'abs_delta_volume'
    ]
}

def main():
    print("=" * 80)
    print("STAGE 93: STEP 4 — MECHANISM-SPECIFIC RESIDUAL MIXTURE (MODEL D)")
    print("=" * 80)
    os.makedirs("results/stage93", exist_ok=True)
    
    df = pd.read_parquet("results/stage93/STAGE93_MECHANISM_TABLE.parquet")
    N = len(df)
    assert N == 1180, f"Expected 1180, got {N}"
    
    y_true = df['y_true'].values
    y_s76 = df['y_stage76'].values
    y_res = df['residual_s76'].values
    complexes = df['complex_id'].values
    
    sst = float(np.sum((y_true - np.mean(y_true))**2))
    base_sse = float(np.sum(y_res**2))
    
    # 5-Fold GroupKFold
    gkf = GroupKFold(n_splits=5)
    e_hat_mixture_oof = np.zeros(N)
    
    # Feature matrix for general gating classifier
    all_mech_feats = sorted(list(set([f for flist in MECHANISM_FEATURES.values() for f in flist])))
    X_gate = df[all_mech_feats].fillna(0.0).values
    
    # Target mechanism labels
    mech_target_cols = [
        'mech_base_readout', 'mech_phosphate_contact',
        'mech_packing_cavity', 'mech_steric_disruption',
        'mech_structural_coupling'
    ]
    
    print("\nTraining Mechanism Mixture under 5-Fold GroupKFold by complex_id...")
    fold_summaries = []
    
    for fold, (tr, va) in enumerate(gkf.split(df, y_res, complexes)):
        tr_df = df.iloc[tr]
        va_df = df.iloc[va]
        
        # 1. Train Mechanism Probability Gating on Training Fold
        # Fit independent calibrated probability estimators for each mechanism
        prob_gates = {}
        for mc in mech_target_cols:
            y_m_tr = tr_df[mc].values
            clf = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=42)
            clf.fit(X_gate[tr], y_m_tr)
            prob_gates[mc] = clf
            
        # 2. Train Mechanism-Specific Residual Experts on Active Training Subsets
        experts = {}
        scalers = {}
        
        # Expert 1: Base Readout
        feats_base = MECHANISM_FEATURES['mech_base_readout']
        mask_base = (tr_df['mech_base_readout'] == 1) | (tr_df['min_base_dist'] <= 4.0)
        X_base_tr = tr_df.loc[mask_base, feats_base].fillna(0.0).values
        y_base_tr = y_res[tr][mask_base]
        sc_b = StandardScaler()
        exp_b = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, min_samples_leaf=15, random_state=42)
        exp_b.fit(sc_b.fit_transform(X_base_tr), y_base_tr)
        experts['mech_base_readout'] = exp_b
        scalers['mech_base_readout'] = sc_b
        
        # Expert 2: Phosphate / Electrostatics
        feats_elec = MECHANISM_FEATURES['mech_phosphate_electrostatic']
        mask_elec = (tr_df['mech_phosphate_contact'] == 1) | (tr_df['mech_electrostatic'] == 1)
        X_elec_tr = tr_df.loc[mask_elec, feats_elec].fillna(0.0).values
        y_elec_tr = y_res[tr][mask_elec]
        sc_e = StandardScaler()
        exp_e = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, min_samples_leaf=20, random_state=42)
        exp_e.fit(sc_e.fit_transform(X_elec_tr), y_elec_tr)
        experts['mech_phosphate_contact'] = exp_e
        scalers['mech_phosphate_contact'] = sc_e
        
        # Expert 3: Packing / Cavity Creation
        feats_pack = MECHANISM_FEATURES['mech_packing_cavity']
        mask_pack = (tr_df['mech_packing_cavity'] == 1) | (tr_df['delta_volume'] < -20.0)
        X_pack_tr = tr_df.loc[mask_pack, feats_pack].fillna(0.0).values
        y_pack_tr = y_res[tr][mask_pack]
        sc_p = StandardScaler()
        exp_p = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, min_samples_leaf=15, random_state=42)
        exp_p.fit(sc_p.fit_transform(X_pack_tr), y_pack_tr)
        experts['mech_packing_cavity'] = exp_p
        scalers['mech_packing_cavity'] = sc_p
        
        # Expert 4: Steric Disruption
        feats_steric = MECHANISM_FEATURES['mech_steric_disruption']
        mask_steric = (tr_df['mech_steric_disruption'] == 1) | (tr_df['delta_volume'] > 20.0)
        X_steric_tr = tr_df.loc[mask_steric, feats_steric].fillna(0.0).values
        y_steric_tr = y_res[tr][mask_steric]
        sc_s = StandardScaler()
        exp_s = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, min_samples_leaf=10, random_state=42)
        exp_s.fit(sc_s.fit_transform(X_steric_tr), y_steric_tr)
        experts['mech_steric_disruption'] = exp_s
        scalers['mech_steric_disruption'] = sc_s
        
        # Expert 5: Structural Coupling
        feats_coup = MECHANISM_FEATURES['mech_structural_coupling']
        mask_coup = (tr_df['mech_structural_coupling'] == 1)
        X_coup_tr = tr_df.loc[mask_coup, feats_coup].fillna(0.0).values
        y_coup_tr = y_res[tr][mask_coup]
        sc_c = StandardScaler()
        exp_c = HistGradientBoostingRegressor(max_depth=2, learning_rate=0.02, min_samples_leaf=10, random_state=42)
        exp_c.fit(sc_c.fit_transform(X_coup_tr), y_coup_tr)
        experts['mech_structural_coupling'] = exp_c
        scalers['mech_structural_coupling'] = sc_c
        
        # 3. Predict Out-of-Fold on Validation Fold
        # Gating probabilities
        va_gate_probs = {}
        for mc in mech_target_cols:
            va_gate_probs[mc] = prob_gates[mc].predict_proba(X_gate[va])[:, 1]
            
        # Expert predictions
        va_expert_preds = {}
        for mc in mech_target_cols:
            feats_k = MECHANISM_FEATURES['mech_phosphate_electrostatic' if mc == 'mech_phosphate_contact' else mc]
            X_k_va = va_df[feats_k].fillna(0.0).values
            X_k_va_scaled = scalers[mc].transform(X_k_va)
            va_expert_preds[mc] = experts[mc].predict(X_k_va_scaled)
            
        # Mixture: e_hat = sum_k P_k(x) * f_k(x) / max(1.0, sum_k P_k(x))
        p_matrix = np.column_stack([va_gate_probs[mc] for mc in mech_target_cols]) # (n_va, 5)
        f_matrix = np.column_stack([va_expert_preds[mc] for mc in mech_target_cols]) # (n_va, 5)
        
        p_sum = np.sum(p_matrix, axis=1)
        # Normalize weights if at least one mechanism active, otherwise smooth decay
        weight_matrix = p_matrix / np.maximum(p_sum[:, None], 1.0)
        e_hat_va_raw = np.sum(weight_matrix * f_matrix, axis=1)
        
        # Conservative shrinkage and tail clipping (-1.5 to +1.5)
        e_hat_va = np.clip(0.85 * e_hat_va_raw, -1.5, 1.5)
        e_hat_mixture_oof[va] = e_hat_va
        
        # Fold metrics
        val_pred = y_s76[va] + e_hat_va
        val_sse = float(np.sum((y_true[va] - val_pred)**2))
        val_s76_sse = float(np.sum((y_true[va] - y_s76[va])**2))
        dsse_fold = val_sse - val_s76_sse
        fold_summaries.append((val_sse, dsse_fold))
        print(f"  Fold {fold}: Val SSE = {val_sse:7.2f} (Delta: {dsse_fold:+.2f})")
        
    # Evaluate Pooled Model D
    y_cand_mix = y_s76 + e_hat_mixture_oof
    eval_mix = evaluate_predictions(y_true, y_cand_mix, base_sse, sst)
    
    print("\n" + "=" * 80)
    print("STAGE 93 MODEL D (MECHANISM MIXTURE) POOLED OOF EVALUATION:")
    print("=" * 80)
    print(f"  Stage 76 Baseline SSE: {base_sse:.4f} (R² = {1.0 - base_sse/sst:+.6f})")
    print(f"  Model D Mixture SSE:   {eval_mix['SSE']:.4f} (R² = {eval_mix['R2']:+.6f})")
    print(f"  Delta SSE vs S76:      {eval_mix['Delta_SSE']:+.4f} kcal²/mol²")
    print(f"  Delta R² vs S76:       {eval_mix['Delta_R2']:+.6f}")
    print(f"  RMSE:                  {eval_mix['RMSE']:.4f} kcal/mol (vs S76: 1.0423)")
    print(f"  MAE:                   {eval_mix['MAE']:.4f} kcal/mol (vs S76: 0.7100)")
    print(f"  Pearson r:             {eval_mix['Pearson_r']:.4f} (vs S76: 0.3764)")
    print(f"  Spearman ρ:            {eval_mix['Spearman_rho']:.4f} (vs S76: 0.4336)")
    
    # Update Model Comparison Table
    df_comp = pd.read_csv("results/stage93/STAGE93_MODEL_COMPARISON.csv")
    new_entry = {
        'Model': 'Model_D_Mechanism_Mixture',
        'Architecture': 'Mixture of Mechanism Experts (P_k * f_k)',
        'SSE': eval_mix['SSE'],
        'R2': eval_mix['R2'],
        'RMSE': eval_mix['RMSE'],
        'MAE': eval_mix['MAE'],
        'Pearson_r': eval_mix['Pearson_r'],
        'Delta_SSE': eval_mix['Delta_SSE'],
        'Delta_R2': eval_mix['Delta_R2']
    }
    df_comp = pd.concat([df_comp, pd.DataFrame([new_entry])], ignore_index=True)
    df_comp.to_csv("results/stage93/STAGE93_MODEL_COMPARISON.csv", index=False)
    
    # Update OOF Predictions Table
    df_oof = pd.read_csv("results/stage93/STAGE93_OOF_PREDICTIONS.csv")
    df_oof['Model_D_Mechanism_Mixture'] = y_cand_mix
    df_oof['Model_D_e_hat'] = e_hat_mixture_oof
    df_oof.to_csv("results/stage93/STAGE93_OOF_PREDICTIONS.csv", index=False)
    
    print("\nUpdated Comparison Table:")
    print(df_comp.to_string(index=False))
    print(f"\n[SAVED] Updated results/stage93/STAGE93_MODEL_COMPARISON.csv")
    print(f"[SAVED] Updated results/stage93/STAGE93_OOF_PREDICTIONS.csv")
    print("=" * 80)

if __name__ == '__main__':
    main()

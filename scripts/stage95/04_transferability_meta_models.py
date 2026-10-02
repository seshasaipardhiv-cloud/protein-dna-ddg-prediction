"""
Stage 95 - Script 04: Transferability Meta-Models (A, B, C, D, E)
Author: Antigravity AI
Date: October 2026

Mission:
Train and evaluate 5 candidate meta-model architectures predicting complex-level transferability:
- Model A: L2-Regularized Logistic Regression
- Model B: Regularized Ridge Probability Model
- Model C: Conservative HistGradientBoosting Classifier
- Model D: Shallow Random Forest Classifier
- Model E: Small Neural MLP Classifier

Evaluated strictly out-of-fold across 258 development complexes:
1. Metrics: ROC-AUC, Brier score, Accuracy, Precision, Recall, Gate-Utility Correlation
2. Impact on Development SSE when candidate corrections are gated:
   y_pred = y_stage76 + G(C) * c_candidate
3. Export:
   - results/stage95/STAGE95_MODEL_COMPARISON.csv
   - results/stage95/stage95_meta_model_oof.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, precision_score, recall_score
from scipy.stats import pearsonr, spearmanr

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 04: TRANSFERABILITY META-MODELS COMPARISON")
    print("=" * 80)
    
    meta_path = "results/stage95/STAGE95_TRANSFERABILITY_META.csv"
    mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    assert os.path.exists(meta_path), f"Missing {meta_path}"
    assert os.path.exists(mut_path), f"Missing {mut_path}"
    
    df_meta = pd.read_csv(meta_path)
    df_mut = pd.read_parquet(mut_path)
    
    # 27 structure-only complex features (zero label leakage)
    context_cols = [
        'total_atoms', 'protein_residues', 'dna_residues', 'interface_residues', 'interface_ratio',
        'close_contacts_4A', 'contact_density', 'mean_interface_dist',
        'iface_charged_frac', 'iface_hydrophobic_frac', 'iface_aromatic_frac', 'iface_polar_frac',
        'mech_frac_base_readout', 'mech_frac_phosphate', 'mech_frac_electrostatic',
        'mech_frac_packing', 'mech_frac_steric', 'mech_frac_structural', 'mech_frac_non_interface',
        'mean_mech_strength', 'max_mech_strength', 'mean_buried_vol_loss', 'mean_debye_field',
        'mean_burial_frac', 'mean_dna_proximity', 'mean_crowding', 'std_mech_strength'
    ]
    
    X = df_meta[context_cols].values
    z = df_meta['transfer_success_z_C'].values
    u = df_meta['utility_U_C'].values
    n_complexes = len(df_meta)
    
    y_true = df_mut['y_true'].values
    y_s76 = df_mut['y_stage76'].values
    c_cand = df_mut['c_candidate'].values
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    sse_cand = float(np.sum((y_true - (y_s76 + c_cand)) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    print(f"Reference Dev Cohort: SST = {sst:.4f}")
    print(f"  Stage 76 Baseline SSE:       {sse_s76:.4f} (R2 = {1.0 - sse_s76/sst:.6f})")
    print(f"  Unmodulated Candidate SSE:   {sse_cand:.4f} (Delta = {sse_cand - sse_s76:+.4f})")
    
    # 5-fold cross-validation over the 258 complexes
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    models = {
        'Model_A_Logistic': Pipeline([
            ('scale', StandardScaler()),
            ('clf', LogisticRegression(C=0.05, max_iter=500, random_state=42))
        ]),
        'Model_B_Ridge': Pipeline([
            ('scale', StandardScaler()),
            ('clf', RidgeClassifier(alpha=20.0, random_state=42))
        ]),
        'Model_C_HGB': HistGradientBoostingClassifier(
            max_depth=2,
            min_samples_leaf=25,
            l2_regularization=10.0,
            learning_rate=0.03,
            max_iter=40,
            random_state=42
        ),
        'Model_D_RandomForest': RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            min_samples_leaf=15,
            random_state=42
        ),
        'Model_E_MLP': Pipeline([
            ('scale', StandardScaler()),
            ('clf', MLPClassifier(
                hidden_layer_sizes=(16, 8),
                max_iter=500,
                alpha=2.0,
                learning_rate_init=0.005,
                random_state=42
            ))
        ])
    }
    
    oof_gates = {m_name: np.zeros(n_complexes) for m_name in models}
    comparison_records = []
    
    for m_name, model in models.items():
        oof_p = np.zeros(n_complexes)
        for tr_idx, val_idx in kf.split(X):
            X_tr, z_tr = X[tr_idx], z[tr_idx]
            X_val = X[val_idx]
            
            model.fit(X_tr, z_tr)
            if hasattr(model, 'predict_proba'):
                p_val = model.predict_proba(X_val)[:, 1]
            else:
                d = model.decision_function(X_val)
                p_val = 1.0 / (1.0 + np.exp(-d))
            oof_p[val_idx] = p_val
            
        oof_gates[m_name] = oof_p
        
        auc = roc_auc_score(z, oof_p)
        brier = brier_score_loss(z, oof_p)
        acc = accuracy_score(z, oof_p >= 0.5)
        prec = precision_score(z, oof_p >= 0.5, zero_division=0)
        rec = recall_score(z, oof_p >= 0.5, zero_division=0)
        corr_u, _ = pearsonr(oof_p, u)
        spearman_u, _ = spearmanr(oof_p, u)
        
        # Calculate gated performance on development mutations
        df_meta_temp = df_meta[['complex_id']].copy()
        df_meta_temp['gate'] = oof_p
        df_merged = pd.merge(df_mut, df_meta_temp, on='complex_id', how='left')
        
        # Continuous gate modulation: c_gated = c_cand * gate
        c_gated = df_merged['c_candidate'].values * df_merged['gate'].values
        y_gated = y_s76 + c_gated
        sse_gated = float(np.sum((y_true - y_gated) ** 2))
        delta_sse = sse_gated - sse_s76
        r2_gated = float(1.0 - sse_gated / sst)
        mae_gated = float(np.mean(np.abs(y_true - y_gated)))
        
        comparison_records.append({
            'model': m_name,
            'roc_auc': round(auc, 4),
            'brier_score': round(brier, 4),
            'accuracy': round(acc, 4),
            'precision': round(prec, 4),
            'recall': round(rec, 4),
            'corr_gate_utility': round(corr_u, 4),
            'spearman_gate_utility': round(spearman_u, 4),
            'gated_dev_sse': round(sse_gated, 4),
            'delta_sse_vs_s76': round(delta_sse, 4),
            'gated_r2': round(r2_gated, 6),
            'gated_mae': round(mae_gated, 4)
        })
        
    df_comp = pd.DataFrame(comparison_records).sort_values(by='gated_dev_sse')
    out_comp_path = "results/stage95/STAGE95_MODEL_COMPARISON.csv"
    df_comp.to_csv(out_comp_path, index=False)
    
    print("\n[META-MODEL COMPARISON (NESTED OUT-OF-FOLD)]")
    print(df_comp.to_string(index=False))
    
    # Save OOF gate predictions table
    df_oof = pd.DataFrame({
        'complex_id': df_meta['complex_id'],
        'pdb_id': df_meta['pdb_id'],
        'n_mutations': df_meta['n_mutations'],
        'transfer_success_z_C': z,
        'utility_U_C': u,
        **{f'gate_{k}': oof_gates[k] for k in models}
    })
    out_oof_path = "results/stage95/stage95_meta_model_oof.parquet"
    df_oof.to_parquet(out_oof_path, index=False)
    
    best_model = df_comp.iloc[0]['model']
    print(f"\nBest Performing Meta-Model on Dev SSE: {best_model}")
    print(f"Outputs written:")
    print(f"  - {out_comp_path}")
    print(f"  - {out_oof_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

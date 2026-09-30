"""
Stage 63 - Script 17: Rank to Energy Distillation
Trains a distilled student model predicting both latent ranking coordinate s_student
and calibrated energy y_student from transformation, structural, and interaction descriptors,
regularized by teacher targets and thermodynamic cycle consistency.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 63 - Step 17: Rank to Energy Distillation ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    diff_df = pd.read_csv("results/stage63/stage63_graph_diffusion.csv")
    cycle_df = pd.read_csv("results/stage63/stage63_cycle_consistency.csv")
    
    # Feature columns: transformation + structural + interaction + stage62 prediction
    feature_cols = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 
                    'delta_aromatic', 'blosum62_score', 'is_to_alanine', 'is_from_alanine',
                    'wt_sasa', 'mut_sasa', 'delta_sasa', 'min_dna_distance', 
                    'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil',
                    'total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts', 
                    'hb_total', 'delta_elec_energy', 'delta_vdw_energy', 'y_stage62_dev']
                    
    X_raw = nodes_df[feature_cols].values
    y_true = nodes_df['y_true'].values
    s_teacher = diff_df['S_diffused_opt'].values
    cycle_trust = cycle_df['cycle_trust'].values
    folds = nodes_df['fold'].values
    N = len(y_true)
    
    oof_s_student = np.zeros(N)
    oof_y_student = np.zeros(N)
    
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr])
        X_va = scaler.transform(X_raw[va])
        
        # 1. Distill teacher ranking geometry: student learns s_teacher
        # Weight by cycle trust (higher trust on thermodynamically consistent cycles)
        m_rank = Ridge(alpha=15.0, random_state=42)
        m_rank.fit(X_tr, s_teacher[tr], sample_weight=cycle_trust[tr])
        oof_s_student[va] = m_rank.predict(X_va)
        
        # 2. Jointly predict calibrated ddG conditioned on distilled ranking feature
        X_joint_tr = np.column_stack([X_tr, s_teacher[tr]])
        X_joint_va = np.column_stack([X_va, oof_s_student[va]])
        
        m_energy = Ridge(alpha=20.0, random_state=42)
        m_energy.fit(X_joint_tr, y_true[tr], sample_weight=cycle_trust[tr])
        oof_y_student[va] = m_energy.predict(X_joint_va)
        
    corr_s = float(np.corrcoef(oof_s_student, s_teacher)[0, 1])
    corr_y = float(np.corrcoef(oof_y_student, y_true)[0, 1])
    rmse_y = float(np.sqrt(np.mean((oof_y_student - y_true) ** 2)))
    
    print(f"Distilled student performance (OOF):")
    print(f"  Fidelity to teacher ranking coordinate: {corr_s:.4f}")
    print(f"  Student correlation with ddG:           {corr_y:.4f}")
    print(f"  Student RMSE with ddG:                  {rmse_y:.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'fold': folds,
        'y_true': y_true,
        's_teacher': s_teacher,
        's_student': oof_s_student,
        'y_student': oof_y_student
    })
    
    out_path = "results/stage63/stage63_distillation.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved distillation results to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()

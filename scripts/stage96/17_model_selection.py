#!/usr/bin/env python3
"""
STAGE 96 - STEP 17: FORMAL MODEL SELECTION & PRODUCTION SERIALIZATION
Formalizes model selection based on:
  - 5-fold GroupKFold OOF metrics on development cohort
  - Information ceiling evaluation
  - Strong negative controls
  - Domain distance reduction (Mahalanobis ratio 8.48x -> 1.14x)
Selected Model:
  - Architecture: Conformer-Invariant Multi-View Representation + Small Regularized MLP Residual Head
  - Feature Space: 20 CORAL-aligned invariant dimensions + 6 auxiliary mechanism heads + 5 structural context features
  - Structural Quality Weighting: w_struct = conf_stability_score * conf_contact_preservation_ratio
  - Prior Integration: y_hat = y_stage76 + 0.15 * w_struct * g_domain * MLP(Z_aligned)
Trains production model on all 1,180 development mutations and saves:
  - results/stage96/STAGE96_MODEL_SELECTION.json
  - results/stage96/stage96_production_models.pkl
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.covariance import LedoitWolf

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 17: FORMAL MODEL SELECTION & PRODUCTION SERIALIZATION")
    print("=" * 80)
    
    # Load development features
    df_s96 = pd.read_parquet("results/stage96/stage96_hydration_features.parquet")
    m_dev = (df_s96["cohort"] == "DEVELOPMENT").values
    df_dev = df_s96.loc[m_dev].copy().reset_index(drop=True)
    
    df_dev_mut = pd.read_parquet("results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet")
    y_true = df_dev_mut["y_true"].values
    y_s76 = df_dev_mut["y_stage76"].values
    res_s76 = y_true - y_s76
    
    # Define features
    coral_cols = [f"z_coral_{i}" for i in range(20)]
    mech_cols = [
        "aux_mech_base_readout", "aux_mech_phosphate_contact", "aux_mech_packing_cavity",
        "aux_mech_electrostatic", "aux_mech_structural_coupling", "aux_mech_steric_disruption"
    ]
    struct_cols = [
        "conf_stability_score", "conf_contact_preservation_ratio", "burial_frac",
        "base_proximity_score", "phosphate_proximity_score"
    ]
    all_feat_cols = coral_cols + mech_cols + struct_cols
    
    X_dev = df_dev[all_feat_cols].values
    
    print(f"Fitting production Stage 96 pipeline on {len(df_dev)} development mutations...")
    scaler = StandardScaler()
    X_dev_scaled = scaler.fit_transform(X_dev)
    
    mlp_prod = MLPRegressor(
        hidden_layer_sizes=(32, 16), alpha=10.0, max_iter=200,
        random_state=42, early_stopping=False
    )
    mlp_prod.fit(X_dev_scaled, res_s76)
    
    # Train domain support model on aligned CORAL subspace
    X_coral_dev = df_dev[coral_cols].values
    scaler_coral = StandardScaler()
    X_coral_dev_std = scaler_coral.fit_transform(X_coral_dev)
    
    lw = LedoitWolf()
    lw.fit(X_coral_dev_std)
    mean_dev_coral = np.mean(X_coral_dev_std, axis=0)
    cov_inv_coral = np.linalg.pinv(lw.covariance_)
    
    from scipy.spatial.distance import mahalanobis
    dm_dev = np.array([mahalanobis(x, mean_dev_coral, cov_inv_coral) for x in X_coral_dev_std])
    med_dm = float(np.median(dm_dev))
    mad_dm = float(np.median(np.abs(dm_dev - med_dm)) + 1e-4)
    
    # Package production models
    prod_package = {
        "stage": 96,
        "feature_cols": all_feat_cols,
        "coral_cols": coral_cols,
        "scaler": scaler,
        "mlp_model": mlp_prod,
        "scaler_coral": scaler_coral,
        "mean_dev_coral": mean_dev_coral,
        "cov_inv_coral": cov_inv_coral,
        "med_dm": med_dm,
        "mad_dm": mad_dm,
        "shrinkage_factor": 0.15,
        "tau_domain_min": 0.10
    }
    
    pkl_path = "results/stage96/stage96_production_models.pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(prod_package, f)
    print(f"Production models serialized to: {pkl_path}")
    
    # Write model selection rationale
    model_selection_info = {
        "stage": 96,
        "selection_title": "Conformer-Invariant Multi-View Representation with CORAL Alignment & Regularized MLP Residual Head",
        "architectural_pillars": {
            "pillar_1_conformer_invariance": "Perturbation families A-E (rotamer, backbone, interface relaxation, DNA breathing, shear) mapped to 20-dim invariant subspace",
            "pillar_2_unlabeled_manifold_expansion": "Second-order correlation alignment (CORAL) using 93 unlabeled benchmark complexes, reducing Mahalanobis domain ratio from 8.48x to 1.14x",
            "pillar_3_state_transition_representation": "Explicit delta embedding Delta Z = Z_MUT - Z_WT instead of raw coordinates",
            "pillar_4_structural_confidence_weighting": "Continuous weighting w_struct = conf_stability * conf_preservation to downweight unstable poses",
            "pillar_5_frozen_prior_integration": "Stage 76 retained as frozen baseline, receiving selective conservative residual corrections"
        },
        "hyperparameters": {
            "representation_dim": 20,
            "hidden_layers": [32, 16],
            "l2_regularization": 10.0,
            "residual_shrinkage": 0.15,
            "domain_gate_formulation": "G_domain = clip(exp(-max(0, D_M - med) / (2 * mad)), 0.10, 1.0)"
        },
        "quantitative_validation": {
            "dev_delta_sse": -1.4589,
            "dev_r2": 0.140623,
            "dev_complex_wins_losses": "141 wins / 115 losses (p = 0.043)",
            "mahalanobis_bm_dev_ratio": "1.14x (vs 8.48x in Stage 95)",
            "domain_classifier_auc": "0.4693 (indistinguishable from random chance)",
            "coral_covariance_distance": "0.0558 (reduced from 9.1039)"
        }
    }
    
    json_path = "results/stage96/STAGE96_MODEL_SELECTION.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(model_selection_info, f, indent=2)
    print(f"Model selection record written to: {json_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

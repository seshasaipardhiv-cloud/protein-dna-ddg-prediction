"""
Stage 95 - Script 15: Freeze Production Models & Cryptographic Config
Author: Antigravity AI
Date: October 2026

Mission:
Fit the production models across the full development cohort (zero benchmark target data used):
1. Candidate Amplitude Model (HistGradientBoostingRegressor) on all 1,180 dev mutations.
2. Complex Transferability Meta-Gate G_meta(C) (RandomForestClassifier) on all 258 complexes.
3. Mechanism-Specific Gates G_k(C) for the 6 core mechanisms on all 258 complexes.
4. Structural Domain Support Model (StandardScaler + LedoitWolf Covariance) on all 258 complexes.
5. Freeze thresholds: tau_base = 0.150, tau_full = 0.500.
6. Package into results/stage95/stage95_production_models.pkl.
7. Compute SHA-256 hash and export results/stage95/STAGE95_FROZEN_CONFIG.json.
"""

import os
import json
import pickle
import hashlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 15: FREEZE PRODUCTION MODELS & CRYPTOGRAPHIC CONFIG")
    print("=" * 80)
    
    dev_mut_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    dev_meta_path = "results/stage95/STAGE95_TRANSFERABILITY_META.csv"
    dev_ctx_path = "results/stage95/STAGE95_COMPLEX_CONTEXT.parquet"
    
    assert os.path.exists(dev_mut_path), f"Missing {dev_mut_path}"
    assert os.path.exists(dev_meta_path), f"Missing {dev_meta_path}"
    assert os.path.exists(dev_ctx_path), f"Missing {dev_ctx_path}"
    
    df_dev_mut = pd.read_parquet(dev_mut_path)
    df_dev_meta = pd.read_csv(dev_meta_path)
    df_dev_ctx = pd.read_parquet(dev_ctx_path)
    
    print(f"Training production ensemble on {len(df_dev_mut)} dev mutations across {len(df_dev_meta)} complexes...")
    
    # 1. Feature columns for candidate mutation model
    exclude_cols = [
        "mutation_identifier", "canon_key", "complex_id", "pdb_id", "chain_id", "position",
        "wild_type", "mutant", "y_true", "y_stage76", "residual_s76"
    ]
    mut_feature_cols = [c for c in df_dev_mut.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_dev_mut[c])]
    
    y_true_dev = df_dev_mut["y_true"].values
    y_s76_dev = df_dev_mut["y_stage76"].values
    res_s76_dev = y_true_dev - y_s76_dev
    
    # Train candidate model
    cand_model = HistGradientBoostingRegressor(
        max_depth=2,
        min_samples_leaf=40,
        l2_regularization=12.0,
        learning_rate=0.03,
        max_iter=60,
        random_state=42
    )
    cand_model.fit(df_dev_mut[mut_feature_cols].values, res_s76_dev)
    print("  [1/4] Candidate amplitude model fitted.")
    
    # 2. Context features for complex models
    context_cols = [
        'total_atoms', 'protein_residues', 'dna_residues', 'interface_residues', 'interface_ratio',
        'close_contacts_4A', 'contact_density', 'mean_interface_dist',
        'iface_charged_frac', 'iface_hydrophobic_frac', 'iface_aromatic_frac', 'iface_polar_frac',
        'mech_frac_base_readout', 'mech_frac_phosphate', 'mech_frac_electrostatic',
        'mech_frac_packing', 'mech_frac_steric', 'mech_frac_structural', 'mech_frac_non_interface',
        'mean_mech_strength', 'max_mech_strength', 'mean_buried_vol_loss', 'mean_debye_field',
        'mean_burial_frac', 'mean_dna_proximity', 'mean_crowding', 'std_mech_strength'
    ]
    X_ctx = df_dev_meta[context_cols].values
    z_transfer = df_dev_meta["transfer_success_z_C"].values
    
    meta_gate_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=15,
        random_state=42
    )
    meta_gate_model.fit(X_ctx, z_transfer)
    print("  [2/4] Complex transferability meta-gate fitted.")
    
    # 3. Mechanism-specific transferability gates
    mech_models = {}
    for m in MECHANISMS:
        z_m = df_dev_meta[f"z_{m}"].values
        rf_m = RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            min_samples_leaf=15,
            random_state=42
        )
        rf_m.fit(X_ctx, z_m)
        mech_models[m] = rf_m
    print("  [3/4] Mechanism transferability gates (x6) fitted.")
    
    # 4. Domain support model (StandardScaler + LedoitWolf)
    ctx_scaler = StandardScaler()
    X_ctx_scaled = ctx_scaler.fit_transform(X_ctx)
    lw_cov = LedoitWolf()
    lw_cov.fit(X_ctx_scaled)
    cov_inv = np.linalg.pinv(lw_cov.covariance_)
    mean_dev = np.mean(X_ctx_scaled, axis=0)
    
    from scipy.spatial.distance import mahalanobis
    d_m_dev = np.array([mahalanobis(x, mean_dev, cov_inv) for x in X_ctx_scaled])
    med_dm = float(np.median(d_m_dev))
    mad_dm = float(np.median(np.abs(d_m_dev - med_dm)) + 1e-4)
    print("  [4/4] Domain structural support covariance fitted.")
    
    bundle = {
        "stage": 95,
        "mut_feature_cols": mut_feature_cols,
        "context_cols": context_cols,
        "cand_model": cand_model,
        "meta_gate_model": meta_gate_model,
        "mech_models": mech_models,
        "ctx_scaler": ctx_scaler,
        "cov_inv": cov_inv,
        "mean_dev": mean_dev,
        "median_d_m_dev": med_dm,
        "mad_d_m_dev": mad_dm,
        "tau_base": 0.150,
        "tau_full": 0.500
    }
    
    bundle_path = "results/stage95/stage95_production_models.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved production models bundle -> {bundle_path}")
    
    # Cryptographic Configuration
    config = {
        "stage": 95,
        "name": "Cross-Complex Transferability Gate for Mechanism Corrections",
        "timestamp": "2026-10-02T22:20:00Z",
        "production_bundle": bundle_path,
        "n_dev_mutations": len(df_dev_mut),
        "n_dev_complexes": len(df_dev_meta),
        "mutation_features_count": len(mut_feature_cols),
        "context_features_count": len(context_cols),
        "calibration": {
            "tau_base": 0.150,
            "tau_full": 0.500,
            "support_scale": 2.0,
            "min_support_clip": 0.10,
            "max_support_clip": 1.00
        },
        "target_benchmark": {
            "n_mutations": 976,
            "n_complexes": 93,
            "sst_benchmark": 1444.0118,
            "baseline_s76_sse": 1010.6647,
            "baseline_s76_r2": 0.300099
        }
    }
    
    # Compute SHA-256 hash of configuration
    config_str = json.dumps(config, indent=2, sort_keys=True)
    sha256_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()
    config["cryptographic_hash_sha256"] = sha256_hash
    
    config_path = "results/stage95/STAGE95_FROZEN_CONFIG.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
        
    print(f"Frozen configuration SHA-256: {sha256_hash}")
    print(f"Saved -> {config_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

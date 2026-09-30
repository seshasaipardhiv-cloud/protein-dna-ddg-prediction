"""
Stage 11 - Step 3: Mutation-Centered Molecular & Physics Features
=================================================================
Per Sections 9 & 10 of Stage 11 Mission:
  - Curates and strengthens the mutation-centered molecular representation:
      * Protein: WT/MUT chemistry, delta charge, volume, hydropathy, SASA, packing, local strain
      * DNA: Base changes, transitions/transversions, groove geometry changes, WC H-bonds
      * Interface: Contact loss/gain, H-bond rewiring, salt bridge rewiring, stacking changes
      * Mechanistic Physics Terms: Delta E_elec, Delta E_vdw, Delta E_hbond, Delta E_solv,
        Delta E_pack, Delta E_stack
      * Structural Conformer Metrics: Local RMSD, interface RMSD, clash scores
      * ESM sequence delta embeddings and similarity
  - Uses training-only StandardScaler (zero benchmark leakage).
  - Outputs:
      data/stage11/features/stage11_molecular_features_train.parquet
      data/stage11/features/stage11_molecular_features_bench.parquet
      models/stage11/calibration/molecular_scaler.pkl
      results/stage11/molecular_features_summary.json
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    # 1. Mechanistic Physics Terms (Section 10)
    'Delta_E_elec_kcal', 'Delta_E_vdw_kcal', 'Delta_E_hbond_kcal', 'Delta_E_solv_kcal',
    'Total_MM_Energy_Delta_kcal', 'delta_coulomb', 'delta_hbonds', 'delta_prot_dna_hbonds',
    'delta_salt_bridges', 'delta_stacking', 'delta_packing_density', 'delta_cavity_vol',
    'delta_sasa_proxy', 'delta_pka_shift',

    # 2. Protein Chemistry & Mutational DTA (Section 9)
    'bio_delta_mw', 'bio_delta_volume', 'bio_delta_charge', 'bio_delta_pi',
    'bio_delta_hydropathy', 'bio_delta_hb_donors', 'bio_delta_hb_acceptors',
    'bio_delta_aromaticity', 'bio_delta_polarity', 'bio_is_charge_flip',
    'bio_is_aromatic_lost', 'bio_is_aromatic_gained', 'bio_is_proline_mutation',
    'bio_is_glycine_mutation', 'charge_reversal_flag',

    # 3. DNA Base & Groove Parameters (Section 9)
    'bio_dna_delta_wc_hbonds', 'bio_dna_is_transversion', 'bio_dna_is_transition',
    'bio_dna_major_groove_don_acc_change', 'bio_dna_minor_groove_don_acc_change',

    # 4. Interface Rewiring & Topology (Section 9)
    'contacts_lost', 'contacts_gained', 'contacts_unchanged', 'net_contact_change',
    'hbond_lost', 'hbond_gained', 'net_hbond_change', 'saltbridge_lost', 'saltbridge_gained',
    'net_saltbridge_change', 'stacking_lost', 'stacking_gained', 'net_stacking_change',
    'delta_volume_A3', 'abs_delta_volume_A3', 'delta_interface_density',
    'topo_degree_centrality', 'topo_clustering_coefficient', 'topo_local_coordination_num',
    'topo_dist_to_interface_A', 'topo_interface_contact_density', 'topo_is_core',
    'topo_is_rim', 'topo_is_non_interface',

    # 5. Local Conformer Geometry & Relaxation
    'clash_score_before', 'clash_score_after', 'bond_geometry_error',
    'local_rmsd', 'interface_rmsd', 'mutation_site_rmsd',
    'protein_backbone_rmsd', 'dna_backbone_rmsd',

    # 6. ESM Embeddings (Section 9)
    'esm_cosine_similarity', 'esm_delta_norm', 'esm_euclidean_dist',
    'esm_wt_norm', 'esm_mut_norm'
]

# Add ESM feature channels (first 32 dimensions for compact informative trunk)
ESM_FEAT_COLS = [f"esm_feat_{i}" for i in range(32)]
ALL_FEATURE_COLS = FEATURE_COLUMNS + ESM_FEAT_COLS

def main():
    print("=" * 80)
    print("STAGE 11 - STEP 3: MUTATION-CENTERED MOLECULAR & PHYSICS FEATURES")
    print("=" * 80)

    feat_dir = "data/stage11/features"
    mod_dir = "models/stage11/calibration"
    res_dir = "results/stage11"
    os.makedirs(feat_dir, exist_ok=True)
    os.makedirs(mod_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    # Verify all columns exist
    missing_tr = [c for c in ALL_FEATURE_COLS if c not in df_tr.columns]
    missing_bm = [c for c in ALL_FEATURE_COLS if c not in df_bm.columns]
    assert len(missing_tr) == 0, f"Missing columns in training: {missing_tr}"
    assert len(missing_bm) == 0, f"Missing columns in benchmark: {missing_bm}"

    print(f"Curated {len(ALL_FEATURE_COLS)} molecular & physics feature columns across:")
    print("  - Mechanistic physics energy terms (14)")
    print("  - Protein chemistry & amino acid deltas (15)")
    print("  - DNA base & groove parameters (5)")
    print("  - Interface contact rewiring & topology (24)")
    print("  - Conformer geometry & RMSD (8)")
    print("  - ESM sequence & embedding similarity (5 + 32 = 37)")

    # Extract numeric matrices
    X_tr = df_tr[ALL_FEATURE_COLS].values.astype(float)
    X_bm = df_bm[ALL_FEATURE_COLS].values.astype(float)

    # Check for NaNs and impute with median from training
    tr_medians = np.nanmedian(X_tr, axis=0)
    tr_medians = np.nan_to_num(tr_medians, nan=0.0)

    for j in range(X_tr.shape[1]):
        mask_nan_tr = np.isnan(X_tr[:, j]) | np.isinf(X_tr[:, j])
        X_tr[mask_nan_tr, j] = tr_medians[j]

        mask_nan_bm = np.isnan(X_bm[:, j]) | np.isinf(X_bm[:, j])
        X_bm[mask_nan_bm, j] = tr_medians[j]

    # Fit scaler strictly on training set
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_bm_scaled = scaler.transform(X_bm)

    # Convert to DataFrames
    df_feat_tr = pd.DataFrame(X_tr_scaled, columns=ALL_FEATURE_COLS)
    df_feat_bm = pd.DataFrame(X_bm_scaled, columns=ALL_FEATURE_COLS)

    # Attach identifiers
    df_feat_tr.insert(0, 'mutation_id', df_tr['mutation_id'])
    df_feat_tr.insert(1, 'canonical_mutation_key', df_tr['canonical_mutation_key'])
    df_feat_tr.insert(2, 'pdb_id', df_tr['pdb_id'])
    df_feat_tr.insert(3, 'fold', df_tr['fold'])

    df_feat_bm.insert(0, 'mutation_id', df_bm['mutation_id'])
    df_feat_bm.insert(1, 'canonical_mutation_key', df_bm['canonical_mutation_key'])
    df_feat_bm.insert(2, 'pdb_id', df_bm['pdb_id'])
    df_feat_bm.insert(3, 'fold', df_bm['fold'])

    # Save parquets
    out_tr_path = os.path.join(feat_dir, "stage11_molecular_features_train.parquet")
    out_bm_path = os.path.join(feat_dir, "stage11_molecular_features_bench.parquet")
    df_feat_tr.to_parquet(out_tr_path, index=False)
    df_feat_bm.to_parquet(out_bm_path, index=False)

    print(f"\nSaved Scaled Features:")
    print(f"  Train: {out_tr_path} (Shape: {df_feat_tr.shape})")
    print(f"  Bench: {out_bm_path} (Shape: {df_feat_bm.shape})")

    # Save scaler
    scaler_path = os.path.join(mod_dir, "molecular_scaler.pkl")
    with open(scaler_path, 'wb') as f:
        pickle.dump({
            'scaler': scaler,
            'feature_cols': ALL_FEATURE_COLS,
            'train_medians': tr_medians
        }, f)
    print(f"Saved Molecular Scaler: {scaler_path}")

    # Summary
    summary = {
        "n_train": len(df_feat_tr),
        "n_bench": len(df_feat_bm),
        "n_features": len(ALL_FEATURE_COLS),
        "feature_categories": {
            "physics_energy_terms": 14,
            "protein_chemistry": 15,
            "dna_parameters": 5,
            "interface_rewiring_topology": 24,
            "conformer_geometry_rmsd": 8,
            "esm_embeddings": 37
        },
        "scaler_status": "Fitted strictly on training set (zero benchmark leakage)",
        "nan_inf_count_train": int(np.sum(np.isnan(X_tr_scaled))),
        "nan_inf_count_bench": int(np.sum(np.isnan(X_bm_scaled)))
    }
    out_summary = os.path.join(res_dir, "molecular_features_summary.json")
    with open(out_summary, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Molecular Features Summary: {out_summary}")
    print("=" * 80)

if __name__ == '__main__':
    main()

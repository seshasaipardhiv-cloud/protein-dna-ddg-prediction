"""
Stage 17 - Step 06: Build Transfer-Aware Residual Dataset
=========================================================
Per Stage 17 Requirement 8:
  Assembles the comprehensive residual dataset:
    - Target: y_true - stage14_oof_prediction (strict PDB GroupKFold)
    - Transferred Representations: Filtered & Control (224-dim)
    - Uncertainty Descriptors: sigma_E, energy_std, energy_confidence
    - Novelty Descriptors: esm_euclidean_dist, mutation_site_rmsd, interface_rmsd, saltbridge deltas
    - Structural Descriptors: interface distance, B-factor z-score
    - Condition Descriptors: pH, temperature_k
    - OOD / Manifold Metrics: kNN distance to training manifold, Mahalanobis distance

Outputs:
  results/stage17/stage17_residual_dataset.parquet
  data/stage17/residual_features_train.npz
  data/stage17/residual_features_bench.npz
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.covariance import MinCovDet

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 17 - STEP 06: BUILD TRANSFER-AWARE RESIDUAL DATASET")
    print("=" * 80)

    # 1. Load data
    oof_path = "results/stage17/stage17_oof_predictions.parquet"
    emb_tr_path = "data/stage17/transfer_embeddings_train.npz"
    emb_bm_path = "data/stage17/transfer_embeddings_bench.npz"
    tr_manifest_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    unc_path = "results/stage14/energy_uncertainty.parquet"

    df_oof = pd.read_parquet(oof_path)
    df_tr = pd.read_parquet(tr_manifest_path)
    df_bm = pd.read_parquet(bm_manifest_path)
    df_unc = pd.read_parquet(unc_path)

    emb_tr_data = np.load(emb_tr_path)
    emb_bm_data = np.load(emb_bm_path)

    filt_emb_tr = emb_tr_data['filt_comb']
    filt_emb_bm = emb_bm_data['filt_comb']
    ctrl_emb_tr = emb_tr_data['ctrl_comb']
    ctrl_emb_bm = emb_bm_data['ctrl_comb']

    # 2. Extract Uncertainty Features
    unc_tr_map = df_unc[df_unc['dataset_split'] == 'train'].set_index('mutation_id')
    unc_bm_map = df_unc[df_unc['dataset_split'] == 'benchmark'].set_index('mutation_id')

    sigma_E_tr = np.array([unc_tr_map.loc[m, 'sigma_E'] if m in unc_tr_map.index else 0.5 for m in df_tr['mutation_id']], dtype=np.float32)
    conf_E_tr = np.array([unc_tr_map.loc[m, 'energy_confidence'] if m in unc_tr_map.index else 0.5 for m in df_tr['mutation_id']], dtype=np.float32)
    std_E_tr = np.array([unc_tr_map.loc[m, 'energy_std'] if m in unc_tr_map.index else 0.5 for m in df_tr['mutation_id']], dtype=np.float32)

    sigma_E_bm = np.array([unc_bm_map.loc[m, 'sigma_E'] if m in unc_bm_map.index else 0.5 for m in df_bm['mutation_id']], dtype=np.float32)
    conf_E_bm = np.array([unc_bm_map.loc[m, 'energy_confidence'] if m in unc_bm_map.index else 0.5 for m in df_bm['mutation_id']], dtype=np.float32)
    std_E_bm = np.array([unc_bm_map.loc[m, 'energy_std'] if m in unc_bm_map.index else 0.5 for m in df_bm['mutation_id']], dtype=np.float32)

    # 3. Extract Novelty and Structural Features
    novelty_cols = [
        'esm_euclidean_dist', 'esm_cosine_similarity',
        'mutation_site_rmsd', 'interface_rmsd', 'local_rmsd',
        'net_saltbridge_change', 'topo_dist_to_interface_A', 'topo_b_factor_zscore'
    ]

    def get_clean_array(df, col, default=0.0):
        if col in df.columns:
            vals = df[col].fillna(default).values.astype(np.float32)
            # Clip extreme NaNs or Infs
            vals = np.nan_to_num(vals, nan=default, posinf=default, neginf=default)
            return vals
        return np.full(len(df), default, dtype=np.float32)

    nov_tr_list = [get_clean_array(df_tr, col) for col in novelty_cols]
    nov_bm_list = [get_clean_array(df_bm, col) for col in novelty_cols]

    nov_tr = np.column_stack(nov_tr_list)
    nov_bm = np.column_stack(nov_bm_list)

    # Environmental conditions: pH and temperature_k
    ph_tr = get_clean_array(df_tr, 'ph', default=7.0)
    temp_tr = get_clean_array(df_tr, 'temperature_k', default=298.15)
    ph_bm = get_clean_array(df_bm, 'ph', default=7.0)
    temp_bm = get_clean_array(df_bm, 'temperature_k', default=298.15)

    cond_tr = np.column_stack([ph_tr, temp_tr])
    cond_bm = np.column_stack([ph_bm, temp_bm])

    # 4. Compute OOD and Manifold Distances on Training Embeddings
    print("Fitting Training Manifold Distance Estimators (kNN, Mahalanobis)...")
    knn = NearestNeighbors(n_neighbors=10, metric='euclidean')
    knn.fit(filt_emb_tr)

    knn_dists_tr, _ = knn.kneighbors(filt_emb_tr)
    knn_dists_bm, _ = knn.kneighbors(filt_emb_bm)

    mean_knn_tr = np.mean(knn_dists_tr, axis=1).astype(np.float32)
    mean_knn_bm = np.mean(knn_dists_bm, axis=1).astype(np.float32)

    # PCA projection of embedding (first 10 components) for robust Mahalanobis
    from sklearn.decomposition import PCA
    pca = PCA(n_components=10, random_state=42)
    pca_tr = pca.fit_transform(filt_emb_tr)
    pca_bm = pca.transform(filt_emb_bm)

    cov_est = MinCovDet(random_state=42)
    cov_est.fit(pca_tr)

    md_tr = cov_est.mahalanobis(pca_tr).astype(np.float32)
    md_bm = cov_est.mahalanobis(pca_bm).astype(np.float32)

    # Transfer confidence: higher when knn and mahalanobis are small
    max_knn = float(np.percentile(mean_knn_tr, 95))
    max_md = float(np.percentile(md_tr, 95))

    conf_tr = np.clip(1.0 - (mean_knn_tr / (max_knn * 1.5) + md_tr / (max_md * 1.5)) / 2.0, 0.0, 1.0).astype(np.float32)
    conf_bm = np.clip(1.0 - (mean_knn_bm / (max_knn * 1.5) + md_bm / (max_md * 1.5)) / 2.0, 0.0, 1.0).astype(np.float32)

    # 5. Assemble Comprehensive Feature Matrices
    # Combine: [Filtered Transferred Embeddings (224), Uncertainty (3), Novelty (8), Conditions (2), OOD (3)]
    # Total dimension = 224 + 3 + 8 + 2 + 3 = 240
    extra_tr = np.column_stack([
        sigma_E_tr, conf_E_tr, std_E_tr,
        nov_tr,
        cond_tr,
        mean_knn_tr, md_tr, conf_tr
    ])
    extra_bm = np.column_stack([
        sigma_E_bm, conf_E_bm, std_E_bm,
        nov_bm,
        cond_bm,
        mean_knn_bm, md_bm, conf_bm
    ])

    full_res_feat_tr = np.column_stack([filt_emb_tr, extra_tr])
    full_res_feat_bm = np.column_stack([filt_emb_bm, extra_bm])

    ctrl_res_feat_tr = np.column_stack([ctrl_emb_tr, extra_tr])
    ctrl_res_feat_bm = np.column_stack([ctrl_emb_bm, extra_bm])

    print(f"Full Residual Feature Matrix Shape (Train): {full_res_feat_tr.shape}")
    print(f"Full Residual Feature Matrix Shape (Bench): {full_res_feat_bm.shape}")

    # 6. Save NPZ arrays
    np.savez_compressed(
        "data/stage17/residual_features_train.npz",
        X_res=full_res_feat_tr,
        X_ctrl=ctrl_res_feat_tr,
        y_res=df_oof['stage14_oof_residual'].values,
        y_abs=df_oof['abs_residual'].values,
        y_dir=df_oof['dir_binary'].values,
        y_true=df_oof['y_true'].values,
        y_s14=df_oof['stage14_oof_prediction'].values,
        folds=df_oof['fold'].values,
        is_prot=(df_oof['mutation_type'] == 'protein').values,
        knn_dist=mean_knn_tr,
        mahal_dist=md_tr,
        transfer_conf=conf_tr
    )

    np.savez_compressed(
        "data/stage17/residual_features_bench.npz",
        X_res=full_res_feat_bm,
        X_ctrl=ctrl_res_feat_bm,
        is_prot=(df_bm['mutation_type'] == 'protein').values,
        knn_dist=mean_knn_bm,
        mahal_dist=md_bm,
        transfer_conf=conf_bm
    )

    # 7. Assemble DataFrame for results/stage17/stage17_residual_dataset.parquet
    df_res = pd.DataFrame({
        "mutation_id": df_oof['mutation_id'],
        "complex_id": df_oof['complex_id'],
        "pdb_id": df_oof['pdb_id'],
        "mutation_type": df_oof['mutation_type'],
        "fold": df_oof['fold'],
        "y_true": df_oof['y_true'],
        "stage14_oof_prediction": df_oof['stage14_oof_prediction'],
        "stage14_oof_residual": df_oof['stage14_oof_residual'],
        "abs_residual": df_oof['abs_residual'],
        "sign_residual": df_oof['sign_residual'],
        "transferred_prot_norm": np.linalg.norm(emb_tr_data['filt_prot'], axis=1),
        "transferred_dna_norm": np.linalg.norm(emb_tr_data['filt_dna'], axis=1),
        "transferred_joint_norm": np.linalg.norm(emb_tr_data['filt_joint'], axis=1),
        "stage14_sigma_E": sigma_E_tr,
        "stage14_energy_conf": conf_E_tr,
        "esm_euclidean_dist": nov_tr[:, 0],
        "mutation_site_rmsd": nov_tr[:, 2],
        "interface_rmsd": nov_tr[:, 3],
        "net_saltbridge_change": nov_tr[:, 5],
        "topo_dist_to_interface_A": nov_tr[:, 6],
        "ph": ph_tr,
        "temperature_k": temp_tr,
        "knn_distance": mean_knn_tr,
        "mahalanobis_distance": md_tr,
        "transfer_confidence": conf_tr
    })

    out_parquet = "results/stage17/stage17_residual_dataset.parquet"
    df_res.to_parquet(out_parquet, index=False)
    print(f"Saved residual dataset to: {out_parquet}")
    print("=" * 80)


if __name__ == '__main__':
    main()

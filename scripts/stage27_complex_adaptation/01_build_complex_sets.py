"""
Stage 27 - Step 01: Build Complex Sets & Feature Representations
================================================================
Groups training (N=850, 232 complexes) and benchmark (N=976, 93 complexes)
mutation features by PDB complex to prepare inputs for the Set Encoder.
Input features: 61-dimensional:
  - 48 dim z_mechanism (physics-bottleneck)
  - 12 dim prototype similarities
  - 1 dim partner token (protein=1.0, DNA=0.0)
Saves to data/stage27/complex_sets.npz.
"""

import os
import sys
import numpy as np
import pandas as pd

def build_complex_sets():
    print("=" * 80)
    print("STAGE 27 - STEP 01: BUILD COMPLEX SETS & FEATURE REPRESENTATIONS")
    print("=" * 80)

    os.makedirs("data/stage27", exist_ok=True)

    # 1. Load manifests
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 2. Load mechanism signatures & prototypes
    sigs = np.load("data/stage26/mechanism_signatures.npz")
    protos = np.load("data/stage26/mechanism_prototypes.npz")
    oof_s25 = np.load("data/stage25/stage25_oof_embeddings.npz")

    z_tr = sigs['z_mech_train']
    z_bn = sigs['z_mech_bench']
    p_tr = protos['proto_sims_train']
    p_bn = protos['proto_sims_bench']

    part_tr = np.where(df_train['mutation_class'] == 'PROTEIN', 1.0, 0.0).reshape(-1, 1).astype(np.float32)
    part_bn = np.where(df_bench['mutation_class'] == 'PROTEIN', 1.0, 0.0).reshape(-1, 1).astype(np.float32)

    X_train = np.hstack([z_tr, p_tr, part_tr]).astype(np.float32)
    X_bench = np.hstack([z_bn, p_bn, part_bn]).astype(np.float32)

    cpx_train = df_train['pdb_id'].values.astype('U32')
    cpx_bench = df_bench['pdb_id'].values.astype('U32')

    # Training residual target: r25 = r_true - 0.10 * r_hat_oof
    r25_train = (oof_s25['r_true'] - 0.10 * oof_s25['r_hat_oof']).astype(np.float32)
    y_train = df_train['normalized_ddg_median'].values.astype(np.float64)
    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float64)
    folds_train = df_train['fold'].values.astype(np.int64)

    out_file = "data/stage27/complex_sets.npz"
    np.savez_compressed(
        out_file,
        X_train=X_train,
        X_bench=X_bench,
        cpx_train=cpx_train,
        cpx_bench=cpx_bench,
        r25_train=r25_train,
        y_train=y_train,
        y_bench=y_bench,
        folds_train=folds_train
    )

    print(f"Saved complex set features to {out_file}:")
    print(f"  Train: X={X_train.shape}, Unique Complexes={len(np.unique(cpx_train))}")
    print(f"  Bench: X={X_bench.shape}, Unique Complexes={len(np.unique(cpx_bench))}")
    print(f"  Target r25 SSE: {np.sum(r25_train**2):.4f}")
    print("Step 01 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_complex_sets()

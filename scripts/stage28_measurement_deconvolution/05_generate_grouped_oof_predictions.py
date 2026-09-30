"""
Stage 28 - Step 05: Generate Grouped OOF Predictions & Ablation Evaluation
==========================================================================
Decodes out-of-fold latent biological predictions through ObservationDecoder:
  - Evaluates Model A through Model L variants on OOF training data
  - Computes OOF SSE and R² for each variant
  - Assesses whether observation-layer deconvolution improves prediction of raw targets
Outputs data/stage28/stage28_oof_predictions.npz.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.observation_decoder import ObservationDecoder

def generate_grouped_oof_predictions():
    print("=" * 80)
    print("STAGE 28 - STEP 05: GENERATE GROUPED OOF PREDICTIONS")
    print("=" * 80)

    # 1. Load data
    oof_lat = np.load("data/stage28/oof_latent_predictions.npz")
    lat_targets = np.load("data/stage28/latent_targets.npz", allow_pickle=True)
    graph_data = np.load("data/stage28/observation_graph_data.npz", allow_pickle=True)
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")

    oof_mu_pred = oof_lat['oof_mu_pred']
    y_train = oof_lat['y_train']
    y_base_train = oof_lat['y_base_train']

    b_source = lat_targets['b_source'].item()
    gamma_source = lat_targets['gamma_source'].item()
    a_assay = lat_targets['a_assay'].item()

    df_obs = pd.DataFrame(graph_data['canonical_obs_df'].item())
    keys_train = df_train['canonical_mutation_key'].values

    # Determine dominant source and assay for each training mutation
    train_sources = []
    train_assays = []
    for k in keys_train:
        grp = df_obs[df_obs['canonical_mutation_key'] == k]
        train_sources.append(grp['source'].iloc[0] if len(grp) > 0 else 'UNKNOWN')
        train_assays.append(grp['assay'].iloc[0] if len(grp) > 0 else 'UNKNOWN')
    train_sources = np.array(train_sources)
    train_assays = np.array(train_assays)

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    base_sse = float(np.sum((y_train - y_base_train) ** 2))
    base_r2 = 1.0 - (base_sse / sst_train)

    print(f"Training Baseline (Stage 26 Reference):")
    print(f"  SST : {sst_train:.4f} | SSE : {base_sse:.4f} | R² : {base_r2:.6f}")

    # 2. Evaluate Observation Decoders across ablation variants
    # Variant D: Latent target only (population mode)
    dec_pop = ObservationDecoder(use_source_offset=False, use_source_slope=False, use_assay_effect=False)
    y_pred_D = dec_pop.decode_batch(oof_mu_pred, train_sources, train_assays, population_mode=True)
    sse_D = float(np.sum((y_train - y_pred_D) ** 2))
    r2_D = 1.0 - (sse_D / sst_train)

    # Variant F: Latent + source intercept
    dec_F = ObservationDecoder(b_source=b_source, use_source_offset=True, use_source_slope=False, use_assay_effect=False)
    y_pred_F = dec_F.decode_batch(oof_mu_pred, train_sources, train_assays)
    sse_F = float(np.sum((y_train - y_pred_F) ** 2))
    r2_F = 1.0 - (sse_F / sst_train)

    # Variant G: Latent + source + assay intercept
    dec_G = ObservationDecoder(b_source=b_source, a_assay=a_assay, use_source_offset=True, use_source_slope=False, use_assay_effect=True)
    y_pred_G = dec_G.decode_batch(oof_mu_pred, train_sources, train_assays)
    sse_G = float(np.sum((y_train - y_pred_G) ** 2))
    r2_G = 1.0 - (sse_G / sst_train)

    # Variant H: Latent + source slope
    dec_H = ObservationDecoder(b_source=b_source, gamma_source=gamma_source, a_assay=a_assay, use_source_offset=True, use_source_slope=True, use_assay_effect=True)
    y_pred_H = dec_H.decode_batch(oof_mu_pred, train_sources, train_assays)
    sse_H = float(np.sum((y_train - y_pred_H) ** 2))
    r2_H = 1.0 - (sse_H / sst_train)

    print("\nOOF Ablation Variants Performance on Raw Training Targets:")
    print(f"  Model A (Stage 26 Baseline) : SSE = {base_sse:.4f} | R² = {base_r2:.6f}")
    print(f"  Model D (Latent Only / Pop) : SSE = {sse_D:.4f} | R² = {r2_D:.6f}")
    print(f"  Model F (Latent + Source)   : SSE = {sse_F:.4f} | R² = {r2_F:.6f}")
    print(f"  Model G (Latent + Src + Asy): SSE = {sse_G:.4f} | R² = {r2_G:.6f}")
    print(f"  Model H (Full Slope Decod.) : SSE = {sse_H:.4f} | R² = {r2_H:.6f}")

    # 3. Save OOF predictions
    out_file = "data/stage28/stage28_oof_predictions.npz"
    np.savez_compressed(
        out_file,
        y_train=y_train,
        y_base_train=y_base_train,
        oof_mu_pred=oof_mu_pred,
        y_pred_D=y_pred_D,
        y_pred_F=y_pred_F,
        y_pred_G=y_pred_G,
        y_pred_H=y_pred_H,
        base_sse=base_sse,
        sse_D=sse_D,
        sse_F=sse_F,
        sse_G=sse_G,
        sse_H=sse_H
    )

    print(f"\nSaved OOF predictions to {out_file}")
    print("Step 05 complete.")
    print("=" * 80)

if __name__ == '__main__':
    generate_grouped_oof_predictions()

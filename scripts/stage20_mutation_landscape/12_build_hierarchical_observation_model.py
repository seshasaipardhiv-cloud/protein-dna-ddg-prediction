"""
Stage 20 - Step 12: Build Hierarchical Observation Model
========================================================
Fits regularized source and assay random effects on training residuals:
  y_i = z_i + b_source(i) + b_assay(i) + epsilon_i
Validates shrinkage factors and handles missing metadata safely.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.relative_encoder import SiameseMutationEncoder
from src.models.stage20.absolute_calibrator import MonotonicSplineCalibrator
from src.models.stage20.hierarchical_observation import HierarchicalObservationModel

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 12: BUILD HIERARCHICAL OBSERVATION MODEL")
    print("=" * 80)

    # 1. Load data
    data_x = np.load("data/stage20/mutation_state_train.npz")
    X_train = data_x['X']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)

    sources = df_train['sources_combined'].tolist() if 'sources_combined' in df_train.columns else ['unknown'] * len(y_train)
    assays = df_train['experimental_method'].tolist() if 'experimental_method' in df_train.columns else ['unknown'] * len(y_train)

    # 2. Get baseline calibrated predictions z
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SiameseMutationEncoder(in_dim=X_train.shape[1], hidden_dim=64).to(device)
    model.load_state_dict(torch.load("models/stage20/siamese_pairwise_model.pt", map_location=device))
    model.eval()

    with torch.no_grad():
        _, z_tensor, _ = model.encode(torch.tensor(X_train, dtype=torch.float32).to(device))
        z_train = z_tensor.cpu().numpy().ravel()

    calib = MonotonicSplineCalibrator(n_bins=12).fit(z_train, y_train)
    y_calib = calib.predict(z_train)

    # 3. Fit hierarchical observation model
    obs_model = HierarchicalObservationModel(lambda_source=15.0, lambda_assay=15.0)
    obs_model.fit(y_calib, y_train, sources, assays)

    print("\nLearned Source Offsets (kcal/mol):")
    for src, b in obs_model.source_offsets.items():
        print(f"  {src[:45]:45s} : {b:+.4f}")

    print("\nLearned Assay Offsets (kcal/mol):")
    for assay, b in obs_model.assay_offsets.items():
        print(f"  {assay[:45]:45s} : {b:+.4f}")

    # Evaluate adjusted predictions
    y_adjusted = obs_model.apply(y_calib, sources, assays)
    sse_base = np.sum((y_train - y_calib) ** 2)
    sse_adj = np.sum((y_train - y_adjusted) ** 2)

    print(f"\nBase Calibrated SSE     : {sse_base:.4f}")
    print(f"Observation-Adjusted SSE: {sse_adj:.4f} (Delta: {sse_adj - sse_base:+.4f})")

    summary = {
        "source_offsets": obs_model.source_offsets,
        "assay_offsets": obs_model.assay_offsets,
        "sse_base": float(sse_base),
        "sse_adjusted": float(sse_adj),
        "delta_sse": float(sse_adj - sse_base)
    }
    with open("results/stage20/stage20_observation_model_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Hierarchical observation model completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
Stage 3 - Step 1: Freeze Stage 2 Reference
Generates results/stage3/stage2_frozen_reference.json
Records:
- Stage 2 dataset hashes
- Feature file hashes
- Checkpoint hash
- Scaler hash
- Architecture & configuration
- Internal CV scorecard
- Frozen benchmark scorecard
- Exact training command
- Exact inference command
- Python & package versions
- Confirmation of exact reproduction from checkpoint
"""

import os
import sys
import json
import hashlib
import platform
import numpy as np
import pandas as pd
import joblib
import torch
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import UnifiedCrossAttentionModel, compute_metrics

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("================================================================================")
    print("STAGE 3 - STEP 1: FREEZE STAGE 2 REFERENCE")
    print("================================================================================")

    out_dir = "results/stage3"
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "stage2_frozen_reference.json")

    # 1. Hashes of Stage 2 datasets and features
    files_to_hash = {
        "train_dataset_csv": "data/expanded/expanded_train_pool.csv",
        "benchmark_mapping_csv": "data/processed/mutation_structure_mapping_v2.csv",
        "benchmark_tabular_csv": "data/processed/pda_mutpred_feature_matrix.csv",
        "benchmark_physics_csv": "data/processed/physics_features.csv",
        "stage2_esm_train": "data/stage2_features/esm_embeddings_train.npz",
        "stage2_esm_benchmark": "data/stage2_features/esm_embeddings_benchmark.npz",
        "stage2_graphs_train": "data/stage2_features/multiscale_graphs_train.npz",
        "stage2_graphs_benchmark": "data/stage2_features/multiscale_graphs_benchmark.npz",
        "stage2_physics_train": "data/stage2_features/interface_physics_train.csv",
        "stage2_physics_benchmark": "data/stage2_features/interface_physics_benchmark.csv",
        "stage2_master_train_features": "data/stage2_features/stage2_master_train_features.npz",
        "stage2_master_benchmark_features": "data/stage2_features/stage2_master_benchmark_features.npz",
        "stage2_checkpoint_pt": "results/stage2/checkpoints/best_cross_attention_model.pt",
        "stage2_scaler_joblib": "results/stage2/checkpoints/scaler_stage2.joblib",
        "stage2_internal_scorecard_csv": "results/stage2/internal_validation_scorecard.csv",
        "stage2_benchmark_scorecard_csv": "results/stage2/frozen_benchmark_scorecard.csv",
        "stage2_benchmark_predictions_csv": "results/stage2/frozen_benchmark_predictions.csv",
        "stage2_run_metadata_json": "results/stage2/run_metadata.json"
    }

    file_hashes = {}
    for name, path in files_to_hash.items():
        h = compute_sha256(path)
        file_hashes[name] = {
            "path": path,
            "sha256": h,
            "size_bytes": os.path.getsize(path) if os.path.exists(path) else 0
        }
        print(f"  [HASH] {name}: {h[:16]}... ({file_hashes[name]['size_bytes']} bytes)")

    # 2. Verify reproduction from checkpoint
    print("\nVerifying exact reproduction of benchmark metrics from checkpoint...")
    model = UnifiedCrossAttentionModel(1280, 64, 448, 38, 128, 4, 0.2)
    checkpoint_path = "results/stage2/checkpoints/best_cross_attention_model.pt"
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()

    scaler = joblib.load("results/stage2/checkpoints/scaler_stage2.joblib")
    bench_data = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    bm_esm = torch.tensor(bench_data['esm_feats'], dtype=torch.float32)
    bm_wt = torch.tensor(bench_data['wt_graph_feats'], dtype=torch.float32)
    bm_delta = torch.tensor(bench_data['multiscale_graph_feats'], dtype=torch.float32)
    bm_phys = torch.tensor(scaler.transform(bench_data['phys_feats']), dtype=torch.float32)
    y_true = bench_data['y']

    with torch.no_grad():
        preds = model(bm_esm, bm_wt, bm_delta, bm_phys).numpy()

    reproduced_metrics = compute_metrics(y_true, preds)

    df_score = pd.read_csv("results/stage2/frozen_benchmark_scorecard.csv")
    stage2_row = df_score[df_score['System_Phase'].str.contains('Stage 2')].iloc[0]

    reproduced = (
        round(reproduced_metrics['Pearson_r'], 4) == round(float(stage2_row['Pearson_r']), 4) and
        round(reproduced_metrics['R2'], 4) == round(float(stage2_row['R2']), 4) and
        round(reproduced_metrics['MAE'], 4) == round(float(stage2_row['MAE']), 4)
    )

    print(f"  Reproduced Pearson r: {reproduced_metrics['Pearson_r']:.4f} (Expected: {stage2_row['Pearson_r']})")
    print(f"  Reproduced R2:        {reproduced_metrics['R2']:.4f} (Expected: {stage2_row['R2']})")
    print(f"  Reproduced MAE:       {reproduced_metrics['MAE']:.4f} (Expected: {stage2_row['MAE']})")
    print(f"  Reproduction Status:  {'EXACT MATCH CONFIRMED' if reproduced else 'MISMATCH'}")

    # 3. Environment & Package Versions
    import sklearn
    import scipy
    import Bio
    package_versions = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "biopython": Bio.__version__
    }

    # 4. Assemble Reference JSON
    reference_data = {
        "metadata": {
            "title": "Stage 2 Frozen Baseline Reference Documentation",
            "purpose": "Freeze Stage 2 model, artifacts, and scores for Stage 3 forensic audit",
            "reproduction_verified": reproduced
        },
        "exact_commands": {
            "training_command": ".\\.venv\\Scripts\\python.exe scripts/stage2/08_train_models.py",
            "inference_command": ".\\.venv\\Scripts\\python.exe scripts/stage2/09_evaluate_frozen_benchmark.py"
        },
        "file_hashes": file_hashes,
        "environment": package_versions,
        "model_architecture": {
            "name": "UnifiedCrossAttentionModel",
            "esm_dim": 1280,
            "wt_graph_dim": 64,
            "multiscale_graph_dim": 448,
            "physics_dim": 38,
            "d_model": 128,
            "num_heads": 4,
            "dropout": 0.2,
            "loss": "HuberLoss(delta=1.0)",
            "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
            "epochs": 50,
            "batch_size": 32
        },
        "internal_cv_scorecard": pd.read_csv("results/stage2/internal_validation_scorecard.csv").to_dict(orient="records"),
        "frozen_benchmark_scorecard": df_score.to_dict(orient="records"),
        "reproduced_benchmark_metrics": reproduced_metrics
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(reference_data, f, indent=2)

    print(f"\n[SAVED] Frozen reference saved to: {out_json}")
    assert reproduced, "Stage 2 checkpoint failed to reproduce frozen benchmark scorecard!"
    print("Step 1 complete successfully.")

if __name__ == '__main__':
    main()

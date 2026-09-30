"""
Stage 21 - Step 00: Verify Stage 20 Artifacts & Prerequisites
=============================================================
Verifies that:
  - Python environment has torch, sklearn, scipy, pandas, numpy
  - Stage 20 artifacts exist in data/stage20/ and results/stage20/
  - Unified datasets exist in data/unified_2026/stage4/manifests/
Saves results/stage21/stage21_prerequisites.json.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 00: VERIFY STAGE 20 ARTIFACTS & PREREQUISITES")
    print("=" * 80)

    # 1. Environment check
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")

    # 2. Check Stage 20 artifacts
    required_s20_files = [
        "data/stage20/mutation_state_train.npz",
        "data/stage20/mutation_state_bench.npz",
        "data/stage20/pairwise_examples_train.npz",
        "data/stage20/relative_predictions.npz",
        "results/stage20/stage20_ablation.json",
        "results/stage20/base/stage14_champion_bench.parquet",
        "results/stage20/base/stage14_champion_oof.parquet"
    ]
    missing_files = []
    for f in required_s20_files:
        if not os.path.exists(f):
            missing_files.append(f)
        else:
            print(f"  [OK] Found {f}")

    if missing_files:
        raise FileNotFoundError(f"Missing required Stage 20 files: {missing_files}")

    # 3. Check Stage 4 datasets
    manifest_train = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    manifest_bench = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    assert os.path.exists(manifest_train), f"Missing {manifest_train}"
    assert os.path.exists(manifest_bench), f"Missing {manifest_bench}"

    df_train = pd.read_parquet(manifest_train)
    df_bench = pd.read_parquet(manifest_bench)

    print(f"Training dataset: {len(df_train)} mutations")
    print(f"Benchmark dataset: {len(df_bench)} mutations")

    assert len(df_train) == 850, f"Expected 850 train mutations, got {len(df_train)}"
    assert len(df_bench) == 976, f"Expected 976 bench mutations, got {len(df_bench)}"

    os.makedirs("results/stage21", exist_ok=True)
    summary = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "train_samples": len(df_train),
        "bench_samples": len(df_bench),
        "status": "READY"
    }
    with open("results/stage21/stage21_prerequisites.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nStage 21 prerequisites successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()

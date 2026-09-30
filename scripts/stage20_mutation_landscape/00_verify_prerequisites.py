"""
Stage 20 - Step 00: Verify Prerequisites & Environment
======================================================
Verifies environment, directory tree, dependencies, and upstream data assets.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
import scipy
import sklearn

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 00: VERIFY PREREQUISITES & ENVIRONMENT")
    print("=" * 80)

    dirs = [
        "scripts/stage20_mutation_landscape",
        "data/stage20",
        "results/stage20",
        "results/stage20/base",
        "results/stage20/figures",
        "figures/stage20",
        "reports/stage20",
        "tests/stage20",
        "src/models/stage20"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Directory ready: {d}")

    # Required upstream files
    required_files = [
        "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet",
        "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet",
        "results/stage19/base/stage14_champion_bench.parquet",
        "results/stage19/base/stage14_champion_oof.parquet",
        "data/stage18/local_geometry_train.npz",
        "data/stage18/local_geometry_bench.npz"
    ]

    status = {}
    for f in required_files:
        exists = os.path.exists(f)
        status[f] = exists
        print(f"File {'EXISTS' if exists else 'MISSING'}: {f}")
        assert exists, f"Missing critical file: {f}"

    manifest = {
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "scipy_version": scipy.__version__,
        "sklearn_version": sklearn.__version__,
        "required_files": status
    }

    with open("results/stage20/stage20_prerequisites.json", "w") as fp:
        json.dump(manifest, fp, indent=2)

    print("\nPrerequisites successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()

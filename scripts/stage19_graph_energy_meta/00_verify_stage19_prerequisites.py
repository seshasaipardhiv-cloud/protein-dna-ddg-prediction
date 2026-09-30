"""
Stage 19 - Step 00: Verify Stage 19 Prerequisites & Environment
==============================================================
Per Stage 19 Section 5:
Verifies required environment, directory tree, dependencies, and data pools.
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
    print("STAGE 19 - STEP 00: VERIFY PREREQUISITES & ENVIRONMENT")
    print("=" * 80)

    dirs = [
        "scripts/stage19_graph_energy_meta",
        "data/stage19",
        "models/stage19",
        "results/stage19",
        "results/stage19/base",
        "results/stage19/figures",
        "figures/stage19",
        "reports/stage19",
        "tests/stage19",
        "src/models/stage19"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Directory ready: {d}")

    # Check key upstream files
    required_files = [
        "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet",
        "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet",
        "results/stage18/base/stage14_champion_bench.parquet",
        "results/stage18/base/stage14_champion_oof.parquet",
        "data/stage18/stage18_filtered_pool.parquet",
        "data/stage18/stage18_full_control_pool.parquet"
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
        "required_files": status,
        "status": "ALL_PREREQUISITES_VERIFIED"
    }

    out_path = "results/stage19/stage19_prerequisites.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nPrerequisites verified. Manifest saved to {out_path}.")
    print("=" * 80)


if __name__ == "__main__":
    main()

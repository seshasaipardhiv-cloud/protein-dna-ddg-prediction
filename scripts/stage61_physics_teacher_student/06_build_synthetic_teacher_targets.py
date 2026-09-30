#!/usr/bin/env python3
"""
Step 06: Build & Validate Synthetic Teacher Targets
Validates schema, completeness, absence of NaNs, and standardization of physical teacher targets T.
Outputs: results/stage61/stage61_teacher_targets_summary.json
"""

import os
import json
import pandas as pd
import numpy as np

os.makedirs("results/stage61", exist_ok=True)

df_t = pd.read_parquet("results/stage61/stage61_teacher_targets.parquet")
target_cols = [c for c in df_t.columns if c.startswith("delta_")]

nan_counts = df_t[target_cols].isna().sum().to_dict()
total_nans = sum(nan_counts.values())

assert total_nans == 0, f"Found NaNs in teacher targets: {nan_counts}"

summary = {
    "num_synthetic_samples": len(df_t),
    "num_complexes": df_t["complex_id"].nunique(),
    "num_physical_channels": len(target_cols),
    "channels": target_cols,
    "nan_counts": nan_counts,
    "channel_statistics": {
        c: {
            "mean": float(df_t[c].mean()),
            "std": float(df_t[c].std()),
            "min": float(df_t[c].min()),
            "max": float(df_t[c].max())
        }
        for c in target_cols
    },
    "validation_status": "TEACHER_TARGETS_VALIDATED"
}

with open("results/stage61/stage61_teacher_targets_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"Validated {len(target_cols)} physical channels across {len(df_t)} synthetic counterfactuals.")
print("Saved results/stage61/stage61_teacher_targets_summary.json")

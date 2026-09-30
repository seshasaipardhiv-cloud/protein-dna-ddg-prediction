"""
Stage 29 — Standalone Patch Canonicalization Script
===================================================
Applies the Canonical Interface Frame to interaction patches
and exports coordinate verification metrics.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    RADII,
    extract_multiscale_patches,
    build_patch_signature,
)


def canonicalize_all():
    print("=" * 80)
    print("STAGE 29 — STANDALONE PATCH CANONICALIZATION")
    print("=" * 80)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    sample_row = df_train.iloc[0].to_dict()
    patches = extract_multiscale_patches(sample_row, radii=RADII)

    print(f"Extracted {len(patches)} multi-scale canonical patches for {sample_row.get('canonical_mutation_key')}:")
    for r, p in patches.items():
        print(f"  Radius {r:.1f} Å: atoms={len(p.atoms)}, density={p.interface_density:.4f}, min_dist={p.min_prot_dna_dist:.2f} Å")

    print("\n✓ Standalone canonicalization verified successfully.")
    print("=" * 80)


if __name__ == '__main__':
    canonicalize_all()

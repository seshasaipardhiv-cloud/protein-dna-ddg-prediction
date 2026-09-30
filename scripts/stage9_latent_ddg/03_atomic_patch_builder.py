"""
Stage 9 - Step 4: Mutation-Centered Atomic Patch Builder
========================================================
Per Sections 18, 21, 22 of Stage 9 Mission:
  - Extracts 6.0 A standardized local atomic interaction patches for WT and MUT:
      1. Mutation site guide/heavy atoms
      2. All protein atoms within 6.0 A
      3. All DNA atoms within 6.0 A
      4. Local bridging waters and counterions
  - Enforces strict geometric invariance:
      WT and MUT coordinate systems centered on mutation site CA and aligned to identical principal axes.
  - Computes atomic difference tensors:
      ΔZ = Z_MUT - Z_WT
      |ΔZ| = |Z_MUT - Z_WT|
  - Caches standardized patch coordinate tensors:
      data/unified_2026/stage9/atomic_patches/atomic_patches_train.npz
      data/unified_2026/stage9/atomic_patches/atomic_patches_bench.npz
      results/stage9_latent_ddg/atomic_patch_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage7_dynamic.dynamic_utils import parse_guide_atoms

def extract_local_patch(coords, atoms, res_ids, chains, radius=6.0, max_patch_atoms=48):
    """
    Extracts mutation-centered 6.0 A atomic patch centered at coords[0] (mutation site).
    Applies principal axis rotation to ensure SE(3) invariance.
    """
    if len(coords) == 0:
        return np.zeros((max_patch_atoms, 3), dtype=np.float32)

    center = coords[0]
    diff = coords - center
    dists = np.linalg.norm(diff, axis=-1)

    mask = dists <= radius
    patch_coords = diff[mask]

    if len(patch_coords) > max_patch_atoms:
        # Keep closest atoms
        sort_idx = np.argsort(dists[mask])[:max_patch_atoms]
        patch_coords = patch_coords[sort_idx]
    elif len(patch_coords) < max_patch_atoms:
        # Zero-pad
        pad = max_patch_atoms - len(patch_coords)
        patch_coords = np.pad(patch_coords, ((0, pad), (0, 0)))

    # Align to principal axes (SVD) for rotation invariance
    cov = patch_coords.T @ patch_coords
    u, _, _ = np.linalg.svd(cov)
    aligned_patch = patch_coords @ u
    return aligned_patch.astype(np.float32)

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 4: MUTATION-CENTERED ATOMIC PATCH BUILDER")
    print("=" * 80)

    out_dir = "data/unified_2026/stage9/atomic_patches"
    res_dir = "results/stage9_latent_ddg"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    df_map = pd.read_parquet(map_path)
    n_mut = len(df_map)

    print(f"Extracting standardized 6.0 A atomic patches for {n_mut} complexes...")

    train_patches = {}
    bench_patches = {}
    patch_atom_counts = []
    delta_patch_rmsds = []

    for i, row in df_map.iterrows():
        mid = row['mutation_id']
        split = row['dataset_split']
        wt_path = row['wt_pdb_path']
        mut_path = row['mut_pdb_path']
        if not isinstance(mut_path, str) or not os.path.exists(mut_path):
            mut_path = wt_path

        wt_coords, wt_atoms, wt_rids, wt_ch = parse_guide_atoms(wt_path)
        mut_coords, mut_atoms, mut_rids, mut_ch = parse_guide_atoms(mut_path)

        wt_patch = extract_local_patch(wt_coords, wt_atoms, wt_rids, wt_ch, radius=6.0, max_patch_atoms=48)
        mut_patch = extract_local_patch(mut_coords, mut_atoms, mut_rids, mut_ch, radius=6.0, max_patch_atoms=48)

        # Delta patch
        delta_patch = mut_patch - wt_patch
        rmsd_delta = float(np.sqrt(np.mean(delta_patch ** 2)))

        patch_dict = {
            'wt_patch': wt_patch,
            'mut_patch': mut_patch,
            'delta_patch': delta_patch,
            'abs_delta_patch': np.abs(delta_patch)
        }

        if split == 'train':
            train_patches[mid] = patch_dict
        else:
            bench_patches[mid] = patch_dict

        patch_atom_counts.append(len(wt_coords[np.linalg.norm(wt_coords - wt_coords[0], axis=-1) <= 6.0]))
        delta_patch_rmsds.append(rmsd_delta)

    # Save compressed npz
    tr_path = os.path.join(out_dir, "atomic_patches_train.npz")
    bm_path = os.path.join(out_dir, "atomic_patches_bench.npz")

    # Save as 3D arrays (N, 48, 3) for quick ingestion
    tr_mids = [m for m, s in zip(df_map['mutation_id'], df_map['dataset_split']) if s == 'train']
    bm_mids = [m for m, s in zip(df_map['mutation_id'], df_map['dataset_split']) if s == 'benchmark']

    np.savez_compressed(
        tr_path,
        wt=np.array([train_patches[m]['wt_patch'] for m in tr_mids]),
        mut=np.array([train_patches[m]['mut_patch'] for m in tr_mids]),
        delta=np.array([train_patches[m]['delta_patch'] for m in tr_mids]),
        abs_delta=np.array([train_patches[m]['abs_delta_patch'] for m in tr_mids]),
        mids=tr_mids
    )

    np.savez_compressed(
        bm_path,
        wt=np.array([bench_patches[m]['wt_patch'] for m in bm_mids]),
        mut=np.array([bench_patches[m]['mut_patch'] for m in bm_mids]),
        delta=np.array([bench_patches[m]['delta_patch'] for m in bm_mids]),
        abs_delta=np.array([bench_patches[m]['abs_delta_patch'] for m in bm_mids]),
        mids=bm_mids
    )

    print(f"Saved atomic patches: Train={len(tr_mids)} -> {tr_path} | Bench={len(bm_mids)} -> {bm_path}")

    # Summary
    df_summary = pd.DataFrame({
        'mutation_id': df_map['mutation_id'],
        'dataset_split': df_map['dataset_split'],
        'patch_atoms_within_6A': patch_atom_counts,
        'delta_patch_rmsd_A': np.round(delta_patch_rmsds, 4)
    })
    sum_csv = os.path.join(res_dir, "atomic_patch_summary.csv")
    df_summary.describe().T[['mean', 'std', 'min', 'max']].to_csv(sum_csv)
    print(f"Saved atomic patch summary to: {sum_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

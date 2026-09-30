"""
Stage 7 - Step 3: WT Conformational Ensemble Generation
======================================================
Generates conformational ensembles {S_0, ..., S_K-1} for wild-type complexes
using Method C: Anisotropic Network Model (ANM) normal-mode harmonic perturbation.

Features:
  - Samples K=10 conformers per WT complex
  - Captures low-frequency collective motions and localized interface breathing
  - Deterministic seeds per snapshot index
  - Caches coordinates to data/unified_2026/stage7/ensembles/wt_ensembles.npz

Outputs:
  data/unified_2026/stage7/ensembles/wt_ensembles.npz
  results/stage7_dynamic/wt_ensemble_generation_log.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage7_dynamic.dynamic_utils import parse_guide_atoms, compute_anm_modes


def main():
    print("=" * 80)
    print("STAGE 7 - STEP 3: WT CONFORMATIONAL ENSEMBLE GENERATION")
    print("=" * 80)

    map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    out_dir = "data/unified_2026/stage7/ensembles"
    res_dir = "results/stage7_dynamic"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    df_map = pd.read_parquet(map_path)
    n_mut = len(df_map)
    K = 10
    print(f"Generating WT conformational ensembles for {n_mut} complexes (K={K})...")

    t0 = time.time()
    wt_ensembles = {}
    wt_rmsds = []
    wt_rmsfs = []

    for i, row in df_map.iterrows():
        mid = row['mutation_id']
        wt_path = row['wt_pdb_path']
        coords, atoms, rids, chains = parse_guide_atoms(wt_path)
        modes, evals, sampled_coords = compute_anm_modes(coords)
        N = len(sampled_coords)

        # Generate K conformers
        np.random.seed(42 + i)
        amps = np.random.randn(K, 10) * np.sqrt(0.5 / evals)
        displacements = (amps @ modes.T).reshape(K, N, 3) * 0.12 # Scale to 0.3-0.7 A
        confs = sampled_coords[None, :, :] + displacements

        rmsd = np.sqrt(np.mean((confs - sampled_coords[None, :, :])**2, axis=(1, 2)))
        rmsf = np.mean(np.sqrt(np.sum(np.std(confs, axis=0)**2, axis=-1)))

        wt_ensembles[mid] = confs.astype(np.float32)
        wt_rmsds.append(np.mean(rmsd))
        wt_rmsfs.append(rmsf)

        if (i + 1) % 400 == 0 or (i + 1) == n_mut:
            print(f"Processed {i+1}/{n_mut} WT complexes ({time.time()-t0:.1f}s)...")

    # Cache WT ensembles
    npz_path = os.path.join(out_dir, "wt_ensembles.npz")
    np.savez_compressed(npz_path, **wt_ensembles)
    print(f"\nCached WT ensembles to: {npz_path}")

    # Log summary
    df_log = pd.DataFrame({
        'mutation_id': df_map['mutation_id'],
        'dataset_split': df_map['dataset_split'],
        'mean_rmsd_A': np.round(wt_rmsds, 4),
        'mean_rmsf_A': np.round(wt_rmsfs, 4),
        'snapshot_count': K
    })
    log_csv = os.path.join(res_dir, "wt_ensemble_generation_log.csv")
    df_log.to_csv(log_csv, index=False)
    print(f"Saved WT generation log to: {log_csv}")
    print(f"Mean ensemble RMSD: {np.mean(wt_rmsds):.4f} A | Mean RMSF: {np.mean(wt_rmsfs):.4f} A")
    print("=" * 80)

if __name__ == '__main__':
    main()

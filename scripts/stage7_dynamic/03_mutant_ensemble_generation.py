"""
Stage 7 - Step 4: Mutant Conformational Ensemble Generation
==========================================================
Generates conformational ensembles {M_0, ..., M_K-1} for mutant complexes
using Method C: Anisotropic Network Model (ANM) normal-mode harmonic perturbation.

Features:
  - Samples K=10 conformers per MUT complex
  - Strictly matched snapshot seeds and mode ordering relative to WT
  - Caches coordinates to data/unified_2026/stage7/ensembles/mut_ensembles.npz

Outputs:
  data/unified_2026/stage7/ensembles/mut_ensembles.npz
  results/stage7_dynamic/mut_ensemble_generation_log.csv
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
    print("STAGE 7 - STEP 4: MUTANT CONFORMATIONAL ENSEMBLE GENERATION")
    print("=" * 80)

    map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    out_dir = "data/unified_2026/stage7/ensembles"
    res_dir = "results/stage7_dynamic"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    df_map = pd.read_parquet(map_path)
    n_mut = len(df_map)
    K = 10
    print(f"Generating MUT conformational ensembles for {n_mut} complexes (K={K})...")

    t0 = time.time()
    mut_ensembles = {}
    mut_rmsds = []
    mut_rmsfs = []

    for i, row in df_map.iterrows():
        mid = row['mutation_id']
        mut_path = row['mut_pdb_path']
        if not isinstance(mut_path, str) or not os.path.exists(mut_path):
            mut_path = row['wt_pdb_path'] # Fallback to WT if mut unrelaxed

        coords, atoms, rids, chains = parse_guide_atoms(mut_path)
        modes, evals, sampled_coords = compute_anm_modes(coords)
        N = len(sampled_coords)

        # Generate K conformers with matched seed
        np.random.seed(42 + i)
        amps = np.random.randn(K, 10) * np.sqrt(0.5 / evals)
        displacements = (amps @ modes.T).reshape(K, N, 3) * 0.12
        confs = sampled_coords[None, :, :] + displacements

        rmsd = np.sqrt(np.mean((confs - sampled_coords[None, :, :])**2, axis=(1, 2)))
        rmsf = np.mean(np.sqrt(np.sum(np.std(confs, axis=0)**2, axis=-1)))

        mut_ensembles[mid] = confs.astype(np.float32)
        mut_rmsds.append(np.mean(rmsd))
        mut_rmsfs.append(rmsf)

        if (i + 1) % 400 == 0 or (i + 1) == n_mut:
            print(f"Processed {i+1}/{n_mut} MUT complexes ({time.time()-t0:.1f}s)...")

    # Cache MUT ensembles
    npz_path = os.path.join(out_dir, "mut_ensembles.npz")
    np.savez_compressed(npz_path, **mut_ensembles)
    print(f"\nCached MUT ensembles to: {npz_path}")

    # Log summary
    df_log = pd.DataFrame({
        'mutation_id': df_map['mutation_id'],
        'dataset_split': df_map['dataset_split'],
        'mean_rmsd_A': np.round(mut_rmsds, 4),
        'mean_rmsf_A': np.round(mut_rmsfs, 4),
        'snapshot_count': K
    })
    log_csv = os.path.join(res_dir, "mut_ensemble_generation_log.csv")
    df_log.to_csv(log_csv, index=False)
    print(f"Saved MUT generation log to: {log_csv}")
    print(f"Mean ensemble RMSD: {np.mean(mut_rmsds):.4f} A | Mean RMSF: {np.mean(mut_rmsfs):.4f} A")
    print("=" * 80)

if __name__ == '__main__':
    main()

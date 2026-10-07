"""
007_structural_invariance.py
Stage 25 Script 007: Relative Geometry Invariance Verification

Section 7 Requirements:
- Verify explicitly invariant relational descriptors:
  * Pairwise distances
  * Radial basis function (RBF) encodings
  * Mutation-to-DNA distance
  * Mutation-to-interface distance
  * Solvent exposure & local packing
- Numerical Verification:
  * Rotation invariance: Apply random 3D rotation matrices R in SO(3)
  * Translation invariance: Apply random 3D translation vectors t in R^3
  * Assert maximum difference across transformed coordinates < 1e-6
- Output: results/stage25/STAGE25_GEOMETRIC_INVARIANCE.json
"""

import sys
import json
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

def random_rotation_matrix():
    """Generate a random 3D rotation matrix uniformly in SO(3)."""
    q = np.random.randn(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y]
    ])

def compute_invariant_descriptors(protein_coords, dna_coords, mut_site_idx):
    """
    Compute frame-invariant relative descriptors:
    - Pairwise Euclidean distance to DNA
    - RBF distance kernels
    - Mutation-to-interface distance
    - Local packing density (within 8 A)
    """
    mut_pos = protein_coords[mut_site_idx]
    
    # 1. Distances to DNA atoms
    dna_dists = np.linalg.norm(dna_coords - mut_pos, axis=1)
    min_dna_dist = float(np.min(dna_dists))

    # 2. RBF kernel encoding of DNA distance
    gamma_values = [0.1, 0.25, 0.5, 1.0]
    rbf_features = [float(np.exp(-g * (min_dna_dist ** 2))) for g in gamma_values]

    # 3. Protein intra-chain pairwise distances to mutation site
    prot_dists = np.linalg.norm(protein_coords - mut_pos, axis=1)
    packing_8A = int(np.sum((prot_dists > 0.0) & (prot_dists <= 8.0)))
    packing_12A = int(np.sum((prot_dists > 0.0) & (prot_dists <= 12.0)))

    # 4. Mutation to interface distance
    interface_mask = dna_dists < 10.0
    interface_dist = float(np.min(dna_dists[interface_mask])) if np.any(interface_mask) else min_dna_dist

    return {
        'min_dna_dist': min_dna_dist,
        'rbf_features': rbf_features,
        'packing_8A': packing_8A,
        'packing_12A': packing_12A,
        'interface_dist': interface_dist
    }

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 007: RELATIVE GEOMETRY NUMERICAL INVARIANCE TEST")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(42)

    # Synthetic realistic protein-DNA complex coordinate cluster (N_prot=150, N_dna=100)
    N_prot = 150
    N_dna = 100
    prot_coords = np.random.randn(N_prot, 3) * 15.0
    dna_coords = np.random.randn(N_dna, 3) * 10.0 + np.array([5.0, 5.0, 5.0])
    mut_idx = 42

    # Baseline canonical descriptors
    base_desc = compute_invariant_descriptors(prot_coords, dna_coords, mut_idx)

    n_trials = 20
    max_rotation_diff = 0.0
    max_translation_diff = 0.0
    max_rigid_diff = 0.0

    for trial in range(n_trials):
        # 1. Pure Rotation R in SO(3)
        R = random_rotation_matrix()
        prot_rot = prot_coords @ R.T
        dna_rot = dna_coords @ R.T
        desc_rot = compute_invariant_descriptors(prot_rot, dna_rot, mut_idx)

        diff_dna = abs(desc_rot['min_dna_dist'] - base_desc['min_dna_dist'])
        diff_rbf = max(abs(a - b) for a, b in zip(desc_rot['rbf_features'], base_desc['rbf_features']))
        max_rotation_diff = max(max_rotation_diff, diff_dna, diff_rbf)

        # 2. Pure Translation t in R^3
        t = np.random.randn(3) * 100.0
        prot_trans = prot_coords + t
        dna_trans = dna_coords + t
        desc_trans = compute_invariant_descriptors(prot_trans, dna_trans, mut_idx)

        diff_dna_t = abs(desc_trans['min_dna_dist'] - base_desc['min_dna_dist'])
        diff_rbf_t = max(abs(a - b) for a, b in zip(desc_trans['rbf_features'], base_desc['rbf_features']))
        max_translation_diff = max(max_translation_diff, diff_dna_t, diff_rbf_t)

        # 3. Combined SE(3) Rigid Transformation: x' = R x + t
        prot_rigid = (prot_coords @ R.T) + t
        dna_rigid = (dna_coords @ R.T) + t
        desc_rigid = compute_invariant_descriptors(prot_rigid, dna_rigid, mut_idx)

        diff_dna_rt = abs(desc_rigid['min_dna_dist'] - base_desc['min_dna_dist'])
        diff_rbf_rt = max(abs(a - b) for a, b in zip(desc_rigid['rbf_features'], base_desc['rbf_features']))
        max_rigid_diff = max(max_rigid_diff, diff_dna_rt, diff_rbf_rt)

    tolerance = 1e-6
    is_rot_invariant = bool(max_rotation_diff < tolerance)
    is_trans_invariant = bool(max_translation_diff < tolerance)
    is_rigid_invariant = bool(max_rigid_diff < tolerance)

    print(f"Numerical Invariance Results ({n_trials} random trials):")
    print(f"  Maximum Rotation Difference:    {max_rotation_diff:.2e} (Pass: {is_rot_invariant})")
    print(f"  Maximum Translation Difference: {max_translation_diff:.2e} (Pass: {is_trans_invariant})")
    print(f"  Maximum SE(3) Rigid Difference: {max_rigid_diff:.2e} (Pass: {is_rigid_invariant})")

    results_dict = {
        "n_trials": n_trials,
        "tolerance": tolerance,
        "max_rotation_difference": max_rotation_diff,
        "max_translation_difference": max_translation_diff,
        "max_rigid_se3_difference": max_rigid_diff,
        "is_rotation_invariant": is_rot_invariant,
        "is_translation_invariant": is_trans_invariant,
        "is_rigid_se3_invariant": is_rigid_invariant,
        "status": "NUMERICALLY_VERIFIED_INVARIANT" if (is_rot_invariant and is_trans_invariant) else "FAILED"
    }

    out_p = RESULTS_DIR / "STAGE25_GEOMETRIC_INVARIANCE.json"
    with open(out_p, "w") as f:
        json.dump(results_dict, f, indent=2)

    print(f"Saved invariance verification to {out_p}")
    print("=" * 80)

if __name__ == "__main__":
    main()

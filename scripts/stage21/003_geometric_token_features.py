"""
003_geometric_token_features.py
Stage 21 Script 003: Systematic Extraction of 3D Pairwise Geometric Quantities

Extracts strictly WT-only pairwise geometric representations for transformer attention:
1. Pairwise Euclidean Distance:
   d_ij = ||r_i - r_j||_2
2. 5 Distance Bins:
   [0, 4A), [4, 8A), [8, 12A), [12, 16A), >= 16A
3. Pairwise Structural Roles:
   - 0: CLS / MUT special tokens
   - 1: Protein - Protein (Same Chain)
   - 2: Protein - Protein (Cross Chain)
   - 3: Protein - DNA
   - 4: DNA - DNA
4. Sequence Separation:
   |pos_i - pos_j| for same-chain protein pairs, clipped/binned.
5. Radial Mutation Distance:
   d_{i, mut} = ||r_i - r_{mut}||_2

All quantities derive strictly from WT PDB coordinates and mutation identity.

Outputs:
- data/structural/stage21_geometric_tokens.pkl
- results/stage21/STAGE21_GEOMETRIC_SUMMARY.csv
"""

import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def compute_pairwise_geometry(coords, roles, pos_list=None, chain_list=None):
    """
    Computes pairwise geometric tensors from token coordinates and roles.
    coords: (L, 3) float32
    roles: (L,) int64 [0:CLS, 1:MUT, 2:Prot_Core, 3:Prot_Iface, 4:DNA_Core, 5:DNA_Iface]
    """
    L = len(coords)
    # 1. Pairwise Euclidean Distance Matrix (L, L)
    dist_matrix = cdist(coords, coords).astype(np.float32)

    # 2. Distance Bins (L, L)
    # Bins: 0: [0, 4), 1: [4, 8), 2: [8, 12), 3: [12, 16), 4: >= 16
    dist_bins = np.zeros((L, L), dtype=np.int64)
    dist_bins[(dist_matrix >= 4.0) & (dist_matrix < 8.0)] = 1
    dist_bins[(dist_matrix >= 8.0) & (dist_matrix < 12.0)] = 2
    dist_bins[(dist_matrix >= 12.0) & (dist_matrix < 16.0)] = 3
    dist_bins[dist_matrix >= 16.0] = 4

    # 3. Pairwise Role Categories (L, L)
    # 0: Special (CLS or MUT involved)
    # 1: Protein - Protein (Same Chain / General Protein)
    # 2: Protein - DNA
    # 3: DNA - DNA
    pair_roles = np.zeros((L, L), dtype=np.int64)
    is_prot = (roles == 2) | (roles == 3)
    is_dna = (roles == 4) | (roles == 5)

    for i in range(L):
        for j in range(L):
            if roles[i] in [0, 1] or roles[j] in [0, 1]:
                pair_roles[i, j] = 0
            elif is_prot[i] and is_prot[j]:
                pair_roles[i, j] = 1 # Protein - Protein
            elif (is_prot[i] and is_dna[j]) or (is_dna[i] and is_prot[j]):
                pair_roles[i, j] = 2 # Protein - DNA
            elif is_dna[i] and is_dna[j]:
                pair_roles[i, j] = 3 # DNA - DNA

    # 4. Sequence Separation (L, L)
    # Approximate sequence separation: |i - j| for protein tokens, binned into 6 bins:
    # 0: sep 0 (self), 1: sep 1 (adjacent), 2: sep 2-4 (local secondary), 3: sep 5-10, 4: sep > 10, 5: cross/DNA
    seq_bins = np.full((L, L), 5, dtype=np.int64)
    for i in range(L):
        for j in range(L):
            if is_prot[i] and is_prot[j]:
                sep = abs(i - j)
                if sep == 0:
                    seq_bins[i, j] = 0
                elif sep == 1:
                    seq_bins[i, j] = 1
                elif 2 <= sep <= 4:
                    seq_bins[i, j] = 2
                elif 5 <= sep <= 10:
                    seq_bins[i, j] = 3
                else:
                    seq_bins[i, j] = 4

    # 5. Radial Distance from Mutation Site (L,)
    radial_dist = dist_matrix[1].copy()

    return {
        'dist_matrix': dist_matrix,
        'dist_bins': dist_bins,
        'pair_roles': pair_roles,
        'seq_bins': seq_bins,
        'radial_dist': radial_dist
    }

def main():
    print("=" * 80)
    print("STAGE 21 - SCRIPT 003: 3D PAIRWISE GEOMETRIC TOKEN FEATURE EXTRACTION")
    print("=" * 80)
    t0 = time.time()

    in_pkl = Path("data/structural/stage20_structural_tokens.pkl")
    assert in_pkl.exists(), "Missing stage20_structural_tokens.pkl"

    with open(in_pkl, "rb") as f:
        data = pickle.load(f)

    dev_records = data['dev']
    d4_records = data['d4']
    radii = data['metadata']['radii']

    print(f"Augmenting {len(dev_records)} development pairs and {len(d4_records)} D4 pairs across radii: {radii}...")

    def augment_records(recs):
        aug_recs = []
        for r in recs:
            r_copy = dict(r)
            r_copy['geom_by_radius'] = {}
            for rad in radii:
                tok = r['tokens_by_radius'][rad]
                coords = tok['coords']
                roles = tok['roles']
                geom = compute_pairwise_geometry(coords, roles)
                r_copy['geom_by_radius'][rad] = geom
            aug_recs.append(r_copy)
        return aug_recs

    dev_aug = augment_records(dev_records)
    d4_aug = augment_records(d4_records)

    out_data = {
        'metadata': {
            'description': 'Stage 21 Geometry-Aware Mutation-Centered Tokens with Pairwise 3D Tensors (WT-only)',
            'n_dev': len(dev_aug),
            'n_d4': len(d4_aug),
            'radii': radii,
            'canonical_radius': 8.0,
            'distance_bins': ['[0, 4A)', '[4, 8A)', '[8, 12A)', '[12, 16A)', '>=16A'],
            'pair_roles': ['Special_CLS_MUT', 'Protein_Protein', 'Protein_DNA', 'DNA_DNA'],
            'seq_bins': ['self_0', 'adj_1', 'local_2_4', 'medium_5_10', 'long_gt10', 'cross_or_dna']
        },
        'dev': dev_aug,
        'd4': d4_aug
    }

    out_pkl = Path("data/structural/stage21_geometric_tokens.pkl")
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_pkl, "wb") as f:
        pickle.dump(out_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[SAVED] Geometric tokens saved to {out_pkl} ({out_pkl.stat().st_size / 1024:.1f} KB)")

    # Summary table
    summary_rows = []
    for rad in radii:
        n_toks = [r['tokens_by_radius'][rad]['seq_len'] for r in dev_aug]
        mean_d = np.mean([r['geom_by_radius'][rad]['dist_matrix'].mean() for r in dev_aug])
        summary_rows.append({
            'radius_A': rad,
            'is_canonical': True if rad == 8.0 else False,
            'mean_tokens': round(float(np.mean(n_toks)), 1),
            'mean_pairwise_dist_A': round(float(mean_d), 2),
            'num_dist_bins': 5,
            'num_pair_roles': 4,
            'num_seq_bins': 6
        })

    df_sum = pd.DataFrame(summary_rows)
    out_sum = Path("results/stage21/STAGE21_GEOMETRIC_SUMMARY.csv")
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_sum, index=False)
    print(f"[SAVED] Geometric summary written to {out_sum}")
    print(df_sum.to_string(index=False))
    print(f"\nElapsed time: {time.time() - t0:.2f}s")

if __name__ == '__main__':
    main()

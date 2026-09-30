"""
Stage 7: Dynamic Structural Ensemble Utilities
==============================================
Shared functions for guide atom parsing, Elastic Network Model (ANM) normal modes,
contact calculations, and DNA groove geometry.
"""

import os
import numpy as np

def parse_guide_atoms(pdb_file):
    """Parses CA (protein) and P/C1' (DNA) guide atoms for ANM calculation."""
    coords, atoms, res_ids, chains = [], [], [], []
    if not isinstance(pdb_file, str) or not os.path.exists(pdb_file):
        return np.zeros((1, 3)), ['CA'], [1], ['A']
    with open(pdb_file, 'r') as f:
        for line in f:
            if line.startswith(('ATOM', 'HETATM')):
                atom_name = line[12:16].strip()
                if atom_name in ('CA', 'P', 'C1\''):
                    try:
                        x = float(line[30:38])
                        y = float(line[38:46])
                        z = float(line[46:54])
                        ch = line[21]
                        rid = int(line[22:26].strip())
                        coords.append([x, y, z])
                        atoms.append(atom_name)
                        res_ids.append(rid)
                        chains.append(ch)
                    except ValueError:
                        continue
    if len(coords) == 0:
        return np.zeros((1, 3)), ['CA'], [1], ['A']
    return np.array(coords), atoms, res_ids, chains

def compute_anm_modes(coords, cutoff=12.0, gamma=1.0, max_atoms=250):
    """Computes slowest normal modes from the ANM Hessian."""
    N = len(coords)
    if N > max_atoms:
        step = int(np.ceil(N / max_atoms))
        coords = coords[::step]
        N = len(coords)

    if N < 4:
        return np.zeros((3*N, 10)), np.ones(10), coords

    diff = coords[:, None, :] - coords[None, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))

    H = np.zeros((3*N, 3*N))
    for i in range(N):
        for j in range(i+1, N):
            d = dists[i, j]
            if 0 < d < cutoff:
                dr = coords[i] - coords[j]
                k_mat = (gamma / (d**2)) * np.outer(dr, dr)
                H[3*i:3*i+3, 3*j:3*j+3] = -k_mat
                H[3*j:3*j+3, 3*i:3*i+3] = -k_mat
                H[3*i:3*i+3, 3*i:3*i+3] += k_mat
                H[3*j:3*j+3, 3*j:3*j+3] += k_mat

    try:
        w, v = np.linalg.eigh(H)
        n_modes = min(10, 3*N - 6)
        if n_modes <= 0:
            return np.zeros((3*N, 10)), np.ones(10), coords
        modes = v[:, 6:6+n_modes]
        evals = np.maximum(w[6:6+n_modes], 1e-4)
        if modes.shape[1] < 10:
            pad = 10 - modes.shape[1]
            modes = np.pad(modes, ((0, 0), (0, pad)))
            evals = np.pad(evals, (0, pad), constant_values=1.0)
        return modes, evals, coords
    except Exception:
        return np.zeros((3*N, 10)), np.ones(10), coords

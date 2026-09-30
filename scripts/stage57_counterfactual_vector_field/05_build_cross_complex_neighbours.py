"""
Stage 57 — Step 05: Build Cross-Complex Transformation Neighbours.
Constructs 4 independent distance matrices:
  1. D_transform:   Distance in transformation vector direction & magnitude
  2. D_environment: Distance in WT structural and physicochemical environment
  3. D_mechanism:   Distance in functional mechanism shifts (electrostatic, vdW, H-bonds)
  4. D_structure:   Distance in complex geometry / interface context
Combines them strictly through nested development CV.
NEVER allows same-PDB neighbours (PDB_i != PDB_j strictly enforced).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist

OUT = Path("results/stage57")
coords_data = np.load(OUT / "stage57_transformation_coordinates.npz", allow_pickle=True)
vec_data    = np.load(OUT / "stage57_mutation_vectors.npz", allow_pickle=True)
df_oof      = pd.read_csv(OUT / "stage57_oof_aligned.csv")

cids_tr  = np.array(df_oof["complex_id"].values, dtype=str)
folds_tr = np.array(df_oof["fold"].values, dtype=int)
e_56_oof = np.array(df_oof["e_56"].values, dtype=np.float32)
N_tr     = len(df_oof)

# Base feature groups
Z_chem_tr   = coords_data["Z_chem_tr"]
Z_struct_tr = coords_data["Z_struct_tr"]
Env_tr      = coords_data["Env_tr"]
V_all_oof   = vec_data["V_all_oof"]
V_hat_oof   = vec_data["V_all_hat_oof"]
mag_oof     = vec_data["mag_all_oof"]

# Additional mechanism & structure features from PDA
df_pda_tr   = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
mech_cols   = ['delta_elec_energy', 'delta_vdw_energy', 'delta_hb_sidechain', 'polar_contacts', 'nonpolar_contacts']
struct_cols = ['rsa_complex', 'interface_exclusion', 'contact_density', 'rin_degree', 'ss_sheet', 'ss_helix']
Mech_tr     = df_pda_tr[mech_cols].values.astype(np.float32)
Struct_tr   = df_pda_tr[struct_cols].values.astype(np.float32)

EPS = 1e-7

def compute_distances_fold(tr_idx, query_idx):
    """
    Computes the 4 distance components between query_idx and tr_idx,
    scaled by intra-fold training medians.
    """
    # 1. D_transform: directional cosine distance + normalized magnitude difference
    # cosine dist: 1 - <u, v>
    V_h_q = V_hat_oof[query_idx]
    V_h_t = V_hat_oof[tr_idx]
    cos_sim = np.clip(np.dot(V_h_q, V_h_t.T), -1.0, 1.0)
    d_dir = (1.0 - cos_sim).astype(np.float32)
    
    m_q = mag_oof[query_idx, None]
    m_t = mag_oof[tr_idx, None].T
    d_mag = (np.abs(m_q - m_t) / (m_q + m_t + EPS)).astype(np.float32)
    D_trans = d_dir + 0.5 * d_mag

    # Standardize Env, Mech, Struct using training set stats
    mu_env, std_env = Env_tr[tr_idx].mean(axis=0), Env_tr[tr_idx].std(axis=0) + EPS
    mu_mech, std_mech = Mech_tr[tr_idx].mean(axis=0), Mech_tr[tr_idx].std(axis=0) + EPS
    mu_str, std_str = Struct_tr[tr_idx].mean(axis=0), Struct_tr[tr_idx].std(axis=0) + EPS

    # 2. D_environment
    D_env = cdist((Env_tr[query_idx] - mu_env)/std_env, (Env_tr[tr_idx] - mu_env)/std_env, metric='euclidean').astype(np.float32)
    # 3. D_mechanism
    D_mech = cdist((Mech_tr[query_idx] - mu_mech)/std_mech, (Mech_tr[tr_idx] - mu_mech)/std_mech, metric='euclidean').astype(np.float32)
    # 4. D_structure
    D_struct = cdist((Struct_tr[query_idx] - mu_str)/std_str, (Struct_tr[tr_idx] - mu_str)/std_str, metric='euclidean').astype(np.float32)

    # Normalize each distance matrix by training median
    med_t = np.median(D_trans) + EPS
    med_e = np.median(D_env) + EPS
    med_m = np.median(D_mech) + EPS
    med_s = np.median(D_struct) + EPS

    return D_trans / med_t, D_env / med_e, D_mech / med_m, D_struct / med_s

# Candidate weight combinations for nested development CV
WEIGHT_GRID = [
    (0.40, 0.25, 0.20, 0.15),
    (0.30, 0.30, 0.20, 0.20),
    (0.50, 0.20, 0.20, 0.10),
    (0.25, 0.25, 0.25, 0.25),
    (0.35, 0.35, 0.15, 0.15),
]

K_NEIGHBOURS = 20
best_weights_per_fold = {}
oof_neighbour_indices = np.full((N_tr, K_NEIGHBOURS), -1, dtype=np.int32)
oof_neighbour_dists   = np.full((N_tr, K_NEIGHBOURS), np.nan, dtype=np.float32)

print("Running nested PDB-grouped CV distance weight selection & cross-complex matching...")

for f in np.unique(folds_tr):
    tr_all = np.where(folds_tr != f)[0]
    va_all = np.where(folds_tr == f)[0]

    # Nested tuning: inside tr_all, split into 3 sub-folds
    sub_folds = folds_tr[tr_all]
    sub_unique = np.unique(sub_folds)

    best_w = None
    best_loss = 1e9

    for w in WEIGHT_GRID:
        losses = []
        for sf in sub_unique:
            sub_tr = tr_all[sub_folds != sf]
            sub_va = tr_all[sub_folds == sf]
            if len(sub_va) < 5: continue

            Dt, De, Dm, Ds = compute_distances_fold(sub_tr, sub_va)
            D_comb = w[0]*Dt + w[1]*De + w[2]*Dm + w[3]*Ds

            # Enforce strict cross-complex: mask out same complex
            cids_sub_va = cids_tr[sub_va]
            cids_sub_tr = cids_tr[sub_tr]
            same_cid_mask = (cids_sub_va[:, None] == cids_sub_tr[None, :])
            D_comb[same_cid_mask] = 1e6

            # Compute local residual slope prediction error on sub_va
            top_k_idx = np.argsort(D_comb, axis=1)[:, :10]
            # Predict residual of sub_va using inverse-distance weighted average of sub_tr residuals
            pred_e = []
            for i_q in range(len(sub_va)):
                nbrs = top_k_idx[i_q]
                dists = D_comb[i_q, nbrs]
                weights = 1.0 / (dists + EPS)
                weights /= weights.sum()
                pred_e.append(np.sum(weights * e_56_oof[sub_tr[nbrs]]))
            loss = np.mean((e_56_oof[sub_va] - np.array(pred_e))**2)
            losses.append(loss)

        mean_loss = np.mean(losses) if len(losses) > 0 else 1e9
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_w = w

    best_weights_per_fold[int(f)] = best_w
    print(f"  Fold {f}: Selected weights (trans, env, mech, struct) = {best_w} (Nested MSE: {best_loss:.4f})")

    # Now compute final neighbours for va_all using tr_all and best_w
    Dt_va, De_va, Dm_va, Ds_va = compute_distances_fold(tr_all, va_all)
    D_comb_va = best_w[0]*Dt_va + best_w[1]*De_va + best_w[2]*Dm_va + best_w[3]*Ds_va

    # Enforce strict cross-complex: PDB_i != PDB_j
    cids_va = cids_tr[va_all]
    cids_tr_fold = cids_tr[tr_all]
    same_cid = (cids_va[:, None] == cids_tr_fold[None, :])
    D_comb_va[same_cid] = 1e6

    # Select top K neighbours
    top_k = np.argsort(D_comb_va, axis=1)[:, :K_NEIGHBOURS]
    for i_q, q_idx in enumerate(va_all):
        nbr_tr_indices = tr_all[top_k[i_q]]
        # Verify complete cross-complex isolation
        for n_idx in nbr_tr_indices:
            assert cids_tr[n_idx] != cids_tr[q_idx], f"LEAKAGE: Same PDB {cids_tr[q_idx]} found in neighbours!"
            assert folds_tr[n_idx] != f, f"LEAKAGE: Same fold {f} found in neighbours!"

        oof_neighbour_indices[q_idx] = nbr_tr_indices
        oof_neighbour_dists[q_idx]   = D_comb_va[i_q, top_k[i_q]]

print("All cross-complex neighbours found with zero same-PDB leakage.")
out_npz = OUT / "stage57_cross_complex_neighbours.npz"
np.savez_compressed(
    out_npz,
    oof_neighbour_indices=oof_neighbour_indices,
    oof_neighbour_dists=oof_neighbour_dists,
    best_weights_per_fold=np.array([best_weights_per_fold[int(f)] for f in sorted(best_weights_per_fold.keys())]),
    k_neighbours=K_NEIGHBOURS
)
print(f"Written cross-complex neighbours → {out_npz}")

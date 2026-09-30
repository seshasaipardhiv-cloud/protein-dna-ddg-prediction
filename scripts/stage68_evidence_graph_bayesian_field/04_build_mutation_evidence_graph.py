"""
Stage 68 - Script 04: Build Mutation Evidence Graph
Constructs multi-relational edge matrices connecting mutations across the non-benchmark experimental landscape:
  - E_operator:    Exact operator (WT->MUT) and reverse operator match
  - E_chemical:    Physicochemical transformation similarity (charge, hydrophobicity, size)
  - E_structure:   Multiscale structural graph topology similarity (448-dim)
  - E_interface:   Interface physics similarity (contacts, SASA, H-bonds, 38-dim)
  - E_environment: Evolutionary local sequence environment similarity (ESM 1280-dim)
  - E_partner:     Partner compatibility (protein-protein vs protein-DNA)
  - E_geometry:    Coordinate deformation / delta graph similarity (64-dim)
  - E_complex:     Complex / fold clustering similarity
  - E_retrieval:   k-NN structural retrieval adjacency
Constructs both dev-dev adjacency (1180 x 1180) and benchmark query adjacency (976 x 1180, strictly target-free).
Outputs:
  results/stage68/stage68_mutation_evidence_graph.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

AA_PROPERTIES = {
    # [Charge, Hydrophobicity, Volume (A^3), Polarity, Aromaticity]
    'A': [0.0, 1.8, 88.6, 0.0, 0.0],
    'R': [1.0, -4.5, 173.4, 1.0, 0.0],
    'N': [0.0, -3.5, 114.1, 1.0, 0.0],
    'D': [-1.0, -3.5, 111.1, 1.0, 0.0],
    'C': [0.0, 2.5, 108.5, 0.0, 0.0],
    'Q': [0.0, -3.5, 143.8, 1.0, 0.0],
    'E': [-1.0, -3.5, 138.4, 1.0, 0.0],
    'G': [0.0, -0.4, 60.1, 0.0, 0.0],
    'H': [0.5, -3.2, 153.2, 1.0, 1.0],
    'I': [0.0, 4.5, 166.7, 0.0, 0.0],
    'L': [0.0, 3.8, 166.7, 0.0, 0.0],
    'K': [1.0, -3.9, 168.6, 1.0, 0.0],
    'M': [0.0, 1.9, 162.9, 0.0, 0.0],
    'F': [0.0, 2.8, 189.9, 0.0, 1.0],
    'P': [0.0, -1.6, 112.7, 0.0, 0.0],
    'S': [0.0, -0.8, 89.0, 1.0, 0.0],
    'T': [0.0, -0.7, 116.1, 1.0, 0.0],
    'W': [0.0, -0.9, 227.8, 0.0, 1.0],
    'Y': [0.0, -1.3, 193.6, 1.0, 1.0],
    'V': [0.0, 4.2, 140.0, 0.0, 0.0],
    # DNA bases
    'DA': [0.0, -0.5, 160.0, 1.0, 1.0],
    'DC': [0.0, -0.8, 140.0, 1.0, 1.0],
    'DG': [0.0, -0.6, 170.0, 1.0, 1.0],
    'DT': [0.0, -0.4, 150.0, 1.0, 1.0]
}

def get_chem_vec(wt, mut):
    p_wt = np.array(AA_PROPERTIES.get(wt, [0.0, 0.0, 120.0, 0.0, 0.0]))
    p_mut = np.array(AA_PROPERTIES.get(mut, [0.0, 0.0, 120.0, 0.0, 0.0]))
    delta = p_mut - p_wt
    return np.concatenate([p_wt, p_mut, delta])

def main():
    print("=== Stage 68 - Step 04: Build Mutation Evidence Graph ===")
    
    # Load features
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    df_bm = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    
    N_dev = len(df_dev)
    N_bm = len(df_bm)
    print(f"  Constructing evidence graph over N_dev = {N_dev} mutations and N_bm = {N_bm} benchmark queries")
    
    wt_dev = np.asarray(df_dev['wild_type'].values)
    mut_dev = np.asarray(df_dev['mutant'].values)
    cmpx_dev = np.asarray(df_dev['complex_id'].values)
    
    wt_bm = np.asarray(df_bm['wild_type'].values)
    mut_bm = np.asarray(df_bm['mutant'].values)
    cmpx_bm = np.asarray(df_bm['complex_id'].values)
    
    # 1. E_operator: exact operator and reverse operator
    print("  Computing E_operator...")
    op_dev = np.array([f"{w}->{m}" for w, m in zip(wt_dev, mut_dev)])
    rev_dev = np.array([f"{m}->{w}" for w, m in zip(wt_dev, mut_dev)])
    op_bm = np.array([f"{w}->{m}" for w, m in zip(wt_bm, mut_bm)])
    
    E_op_dev = (op_dev[:, None] == op_dev[None, :]).astype(np.float32)
    E_op_dev += 0.5 * (op_dev[:, None] == rev_dev[None, :]).astype(np.float32)
    np.fill_diagonal(E_op_dev, 1.0)
    
    E_op_bm = (op_bm[:, None] == op_dev[None, :]).astype(np.float32)
    E_op_bm += 0.5 * (op_bm[:, None] == rev_dev[None, :]).astype(np.float32)
    
    # 2. E_chemical: property delta similarity
    print("  Computing E_chemical...")
    chem_dev = np.array([get_chem_vec(w, m) for w, m in zip(wt_dev, mut_dev)])
    chem_bm = np.array([get_chem_vec(w, m) for w, m in zip(wt_bm, mut_bm)])
    chem_scaler = StandardScaler()
    chem_dev_s = chem_scaler.fit_transform(chem_dev)
    chem_bm_s = chem_scaler.transform(chem_bm)
    
    E_chem_dev = np.clip(cosine_similarity(chem_dev_s), 0.0, 1.0).astype(np.float32)
    E_chem_bm = np.clip(cosine_similarity(chem_bm_s, chem_dev_s), 0.0, 1.0).astype(np.float32)
    
    # 3. E_structure: multiscale graph features similarity
    print("  Computing E_structure...")
    ms_dev = StandardScaler().fit_transform(tr_feats['multiscale_graph_feats'])
    ms_bm  = StandardScaler().fit_transform(bm_feats['multiscale_graph_feats'])
    E_struct_dev = np.clip(cosine_similarity(ms_dev), 0.0, 1.0).astype(np.float32)
    E_struct_bm = np.clip(cosine_similarity(ms_bm, ms_dev), 0.0, 1.0).astype(np.float32)
    
    # 4. E_interface: interface physics similarity
    print("  Computing E_interface...")
    phys_dev = StandardScaler().fit_transform(tr_feats['phys_feats'])
    phys_bm  = StandardScaler().fit_transform(bm_feats['phys_feats'])
    E_iface_dev = np.clip(cosine_similarity(phys_dev), 0.0, 1.0).astype(np.float32)
    E_iface_bm = np.clip(cosine_similarity(phys_bm, phys_dev), 0.0, 1.0).astype(np.float32)
    
    # 5. E_environment: ESM embedding similarity
    print("  Computing E_environment...")
    esm_dev = tr_feats['esm_feats']
    esm_bm  = bm_feats['esm_feats']
    # Normalize ESM features
    esm_dev_norm = esm_dev / (np.linalg.norm(esm_dev, axis=1, keepdims=True) + 1e-8)
    esm_bm_norm  = esm_bm / (np.linalg.norm(esm_bm, axis=1, keepdims=True) + 1e-8)
    E_env_dev = np.clip(np.dot(esm_dev_norm, esm_dev_norm.T), 0.0, 1.0).astype(np.float32)
    E_env_bm  = np.clip(np.dot(esm_bm_norm, esm_dev_norm.T), 0.0, 1.0).astype(np.float32)
    
    # 6. E_partner: partner similarity
    print("  Computing E_partner...")
    part_dev = np.asarray(df_dev['partner_type'].values) if 'partner_type' in df_dev.columns else np.array(['protein']*N_dev)
    # Benchmark in mmCSM-DNA is primarily protein-DNA mutations
    E_part_dev = (part_dev[:, None] == part_dev[None, :]).astype(np.float32)
    E_part_bm = np.ones((N_bm, N_dev), dtype=np.float32) # Broad compatibility
    
    # 7. E_geometry: delta graph features
    print("  Computing E_geometry...")
    d_dev = StandardScaler().fit_transform(tr_feats['delta_graph_feats'])
    d_bm  = StandardScaler().fit_transform(bm_feats['delta_graph_feats'])
    E_geom_dev = np.clip(cosine_similarity(d_dev), 0.0, 1.0).astype(np.float32)
    E_geom_bm = np.clip(cosine_similarity(d_bm, d_dev), 0.0, 1.0).astype(np.float32)
    
    # 8. E_complex: complex-level co-occurrence
    print("  Computing E_complex...")
    E_cmpx_dev = (cmpx_dev[:, None] == cmpx_dev[None, :]).astype(np.float32)
    # Benchmark complexes are unseen by definition under LOCO, so E_cmpx_bm = 0
    E_cmpx_bm = np.zeros((N_bm, N_dev), dtype=np.float32)
    
    # 9. E_retrieval: k-NN graph in joint structural space (k=15)
    print("  Computing E_retrieval...")
    k = 15
    joint_dev = np.hstack([ms_dev[:, :32], phys_dev[:, :16], chem_dev_s[:, :8]])
    joint_bm  = np.hstack([ms_bm[:, :32],  phys_bm[:, :16],  chem_bm_s[:, :8]])
    
    sim_dev = cosine_similarity(joint_dev)
    np.fill_diagonal(sim_dev, -1.0)
    top_k_dev = np.argsort(sim_dev, axis=1)[:, -k:]
    E_ret_dev = np.zeros((N_dev, N_dev), dtype=np.float32)
    for i in range(N_dev):
        E_ret_dev[i, top_k_dev[i]] = sim_dev[i, top_k_dev[i]]
    E_ret_dev = np.clip(E_ret_dev, 0.0, 1.0)
    
    sim_bm = cosine_similarity(joint_bm, joint_dev)
    top_k_bm = np.argsort(sim_bm, axis=1)[:, -k:]
    E_ret_bm = np.zeros((N_bm, N_dev), dtype=np.float32)
    for i in range(N_bm):
        E_ret_bm[i, top_k_bm[i]] = sim_bm[i, top_k_bm[i]]
    E_ret_bm = np.clip(E_ret_bm, 0.0, 1.0)
    
    out_path = "results/stage68/stage68_mutation_evidence_graph.npz"
    np.savez_compressed(
        out_path,
        E_op_dev=E_op_dev, E_op_bm=E_op_bm,
        E_chem_dev=E_chem_dev, E_chem_bm=E_chem_bm,
        E_struct_dev=E_struct_dev, E_struct_bm=E_struct_bm,
        E_iface_dev=E_iface_dev, E_iface_bm=E_iface_bm,
        E_env_dev=E_env_dev, E_env_bm=E_env_bm,
        E_part_dev=E_part_dev, E_part_bm=E_part_bm,
        E_geom_dev=E_geom_dev, E_geom_bm=E_geom_bm,
        E_cmpx_dev=E_cmpx_dev, E_cmpx_bm=E_cmpx_bm,
        E_ret_dev=E_ret_dev, E_ret_bm=E_ret_bm
    )
    print(f"  Successfully built all 9 edge channels. Saved to {out_path}")

if __name__ == "__main__":
    main()

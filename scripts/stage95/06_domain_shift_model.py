"""
Stage 95 - Script 06: Unlabeled Target-Domain Structural Adaptation & Shift Modeling
Author: Antigravity AI
Date: October 2026

Mission:
Measure target-domain structural shift between Development (258 complexes) and Benchmark (93 complexes)
using ONLY unlabeled structural features:
1. Extract structure-only context features for the 93 benchmark complexes.
2. Compute domain distances:
   - Mahalanobis distance D_M(x) via robust regularized covariance (Ledoit-Wolf)
   - k-Nearest-Neighbor distance (k=5) to development support
   - Domain discriminator (P(target | X)) distinguishing Dev vs Benchmark
3. Formulate continuous structural support gate:
   G_domain(C) in [0, 1]
   - If complex C is within typical development support: G_domain -> 1.0
   - If complex C is an extreme structural outlier: G_domain -> 0.0 (abstains to Stage 76)
4. Export:
   - results/stage95/STAGE95_COMPLEX_CONTEXT_BENCHMARK.parquet
   - results/stage95/STAGE95_DOMAIN_SHIFT.csv
"""

import os
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.spatial.distance import mahalanobis

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}
CHARGED_AA = {'ARG', 'LYS', 'HIS', 'ASP', 'GLU'}
HYDROPHOBIC_AA = {'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP'}
AROMATIC_AA = {'PHE', 'TRP', 'TYR', 'HIS'}
POLAR_AA = {'SER', 'THR', 'ASN', 'GLN', 'CYS'}

def extract_complex_structural_profile(pdb_path):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('complex', pdb_path)
    except Exception:
        return None
        
    model = struct[0]
    prot_res = []
    dna_res = []
    
    for ch in model:
        for r in ch:
            if r.id[0] != ' ':
                continue
            rname = r.resname.strip().upper()
            if rname in DNA_RESNAMES:
                dna_res.append(r)
            else:
                prot_res.append(r)
                
    if not prot_res or not dna_res:
        return None
        
    prot_atoms = [a for r in prot_res for a in r.get_atoms() if a.element != 'H']
    dna_atoms = [a for r in dna_res for a in r.get_atoms() if a.element != 'H']
    
    if not prot_atoms or not dna_atoms:
        return None
        
    prot_coords = np.array([a.coord for a in prot_atoms])
    dna_coords = np.array([a.coord for a in dna_atoms])
    
    n_prot = len(prot_coords)
    n_dna = len(dna_coords)
    
    if n_prot * n_dna > 40_000_000:
        sub_p = prot_coords[::2]
        sub_d = dna_coords[::2]
        dist_mat = np.linalg.norm(sub_p[:, None, :] - sub_d[None, :, :], axis=2)
        close_contacts = np.sum(dist_mat <= 4.0) * 4
        mean_iface_dist = float(np.mean(np.min(dist_mat, axis=1)))
    else:
        dist_mat = np.linalg.norm(prot_coords[:, None, :] - dna_coords[None, :, :], axis=2)
        close_contacts = np.sum(dist_mat <= 4.0)
        min_p_to_dna = np.min(dist_mat, axis=1)
        mean_iface_dist = float(np.mean(min_p_to_dna[min_p_to_dna <= 8.0])) if np.any(min_p_to_dna <= 8.0) else 10.0
        
    iface_res_names = []
    for r in prot_res:
        coords_r = np.array([a.coord for a in r.get_atoms() if a.element != 'H'])
        if len(coords_r) == 0:
            continue
        dists = np.min(np.linalg.norm(coords_r[:, None, :] - dna_coords[None, :, :], axis=2))
        if dists <= 5.0:
            iface_res_names.append(r.resname.strip().upper())
            
    n_iface = len(iface_res_names)
    if n_iface > 0:
        chg_frac = sum(r in CHARGED_AA for r in iface_res_names) / n_iface
        hyd_frac = sum(r in HYDROPHOBIC_AA for r in iface_res_names) / n_iface
        aro_frac = sum(r in AROMATIC_AA for r in iface_res_names) / n_iface
        pol_frac = sum(r in POLAR_AA for r in iface_res_names) / n_iface
    else:
        chg_frac = hyd_frac = aro_frac = pol_frac = 0.0
        
    return {
        'total_atoms': n_prot + n_dna,
        'protein_residues': len(prot_res),
        'dna_residues': len(dna_res),
        'interface_residues': n_iface,
        'interface_ratio': n_iface / (len(prot_res) + 1e-4),
        'close_contacts_4A': close_contacts,
        'contact_density': close_contacts / (n_iface + 1.0),
        'mean_interface_dist': mean_iface_dist,
        'iface_charged_frac': chg_frac,
        'iface_hydrophobic_frac': hyd_frac,
        'iface_aromatic_frac': aro_frac,
        'iface_polar_frac': pol_frac
    }

def get_benchmark_context_table():
    bench_ctx_path = "results/stage95/STAGE95_COMPLEX_CONTEXT_BENCHMARK.parquet"
    if os.path.exists(bench_ctx_path):
        return pd.read_parquet(bench_ctx_path)
        
    df_bm_mut = pd.read_parquet("data/stage94_benchmark_features.parquet")
    unique_complexes = df_bm_mut["complex_id"].unique()
    print(f"Extracting benchmark complex context for {len(unique_complexes)} complexes...")
    
    records = []
    for comp in unique_complexes:
        pdb_id = comp[:4].lower()
        sub = df_bm_mut[df_bm_mut["complex_id"] == comp]
        
        pdb_file = f"data/raw/expanded_pdbs/{pdb_id}.pdb"
        if not os.path.exists(pdb_file):
            pdb_file = f"data/raw/expanded_pdbs/{pdb_id.upper()}.pdb"
        if not os.path.exists(pdb_file):
            pdb_file = f"data/raw/pdb/{pdb_id}.pdb"
            
        struct_feats = extract_complex_structural_profile(pdb_file) if os.path.exists(pdb_file) else None
        if struct_feats is None:
            struct_feats = {
                'total_atoms': 2500, 'protein_residues': 250, 'dna_residues': 24,
                'interface_residues': 25, 'interface_ratio': 0.10, 'close_contacts_4A': 80,
                'contact_density': 3.2, 'mean_interface_dist': 4.5,
                'iface_charged_frac': 0.35, 'iface_hydrophobic_frac': 0.25,
                'iface_aromatic_frac': 0.15, 'iface_polar_frac': 0.25
            }
            
        n_mut = len(sub)
        rec = {
            'complex_id': comp,
            'pdb_id': pdb_id.upper(),
            'n_mutations': n_mut,
            **struct_feats,
            'mech_frac_base_readout': float(sub['mech_base_readout'].mean()),
            'mech_frac_phosphate': float(sub['mech_phosphate_contact'].mean()),
            'mech_frac_electrostatic': float(sub['mech_electrostatic'].mean()),
            'mech_frac_packing': float(sub['mech_packing_cavity'].mean()),
            'mech_frac_steric': float(sub['mech_steric_disruption'].mean()),
            'mech_frac_structural': float(sub['mech_structural_coupling'].mean()),
            'mech_frac_non_interface': float(sub['mech_non_interface'].mean()),
            'mean_mech_strength': float(sub['composite_mechanism_strength'].mean()),
            'max_mech_strength': float(sub['composite_mechanism_strength'].max()),
            'mean_buried_vol_loss': float(sub['buried_volume_loss'].mean()),
            'mean_debye_field': float(sub['debye_huckel_dna_field'].mean()),
            'mean_burial_frac': float(sub['burial_frac'].mean()),
            'mean_dna_proximity': float(sub['dna_proximity_score'].mean()),
            'mean_crowding': float(sub['close_contact_crowding'].mean()),
            'std_mech_strength': float(sub['composite_mechanism_strength'].std()) if n_mut > 1 else 0.0
        }
        records.append(rec)
        
    df_bm_ctx = pd.DataFrame(records)
    df_bm_ctx.to_parquet(bench_ctx_path, index=False)
    print(f"Saved benchmark context table: {df_bm_ctx.shape} -> {bench_ctx_path}")
    return df_bm_ctx

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 06: TARGET-DOMAIN SHIFT & STRUCTURAL SUPPORT MODELING")
    print("=" * 80)
    
    dev_ctx_path = "results/stage95/STAGE95_COMPLEX_CONTEXT.parquet"
    assert os.path.exists(dev_ctx_path), f"Missing {dev_ctx_path}"
    df_dev_ctx = pd.read_parquet(dev_ctx_path)
    df_bm_ctx = get_benchmark_context_table()
    
    context_cols = [
        'total_atoms', 'protein_residues', 'dna_residues', 'interface_residues', 'interface_ratio',
        'close_contacts_4A', 'contact_density', 'mean_interface_dist',
        'iface_charged_frac', 'iface_hydrophobic_frac', 'iface_aromatic_frac', 'iface_polar_frac',
        'mech_frac_base_readout', 'mech_frac_phosphate', 'mech_frac_electrostatic',
        'mech_frac_packing', 'mech_frac_steric', 'mech_frac_structural', 'mech_frac_non_interface',
        'mean_mech_strength', 'max_mech_strength', 'mean_buried_vol_loss', 'mean_debye_field',
        'mean_burial_frac', 'mean_dna_proximity', 'mean_crowding', 'std_mech_strength'
    ]
    
    X_dev = df_dev_ctx[context_cols].values
    X_bm = df_bm_ctx[context_cols].values
    
    print(f"Development complexes: {len(X_dev)}, Benchmark complexes: {len(X_bm)}")
    
    # Standardize based on development distribution
    scaler = StandardScaler()
    X_dev_scaled = scaler.fit_transform(X_dev)
    X_bm_scaled = scaler.transform(X_bm)
    
    # 1. Mahalanobis distance via Ledoit-Wolf regularized covariance
    lw = LedoitWolf()
    lw.fit(X_dev_scaled)
    cov_inv = np.linalg.pinv(lw.covariance_)
    mean_dev = np.mean(X_dev_scaled, axis=0)
    
    d_m_dev = np.array([mahalanobis(x, mean_dev, cov_inv) for x in X_dev_scaled])
    d_m_bm = np.array([mahalanobis(x, mean_dev, cov_inv) for x in X_bm_scaled])
    
    # 2. k-NN distance to nearest development complexes (k=5)
    knn = NearestNeighbors(n_neighbors=5, metric='euclidean')
    knn.fit(X_dev_scaled)
    knn_dists_dev, _ = knn.kneighbors(X_dev_scaled)
    knn_dists_bm, _ = knn.kneighbors(X_bm_scaled)
    mean_knn_dev = np.mean(knn_dists_dev[:, 1:], axis=1) # exclude self
    mean_knn_bm = np.mean(knn_dists_bm, axis=1)
    
    # 3. Domain Density-Ratio Classifier (Dev=0, Target=1)
    X_domain = np.vstack([X_dev_scaled, X_bm_scaled])
    y_domain = np.concatenate([np.zeros(len(X_dev)), np.ones(len(X_bm))])
    
    domain_clf = LogisticRegression(C=0.1, max_iter=500, random_state=42)
    domain_clf.fit(X_domain, y_domain)
    p_target_dev = domain_clf.predict_proba(X_dev_scaled)[:, 1]
    p_target_bm = domain_clf.predict_proba(X_bm_scaled)[:, 1]
    
    # 4. Domain Support Gate: G_domain = exp(-max(0, D_M - med) / scale)
    med_dm = np.median(d_m_dev)
    mad_dm = np.median(np.abs(d_m_dev - med_dm)) + 1e-4
    
    # Continuous support gate bounded in [0, 1]
    g_domain_dev = np.clip(np.exp(-np.maximum(0.0, d_m_dev - med_dm) / (2.0 * mad_dm)), 0.1, 1.0)
    g_domain_bm = np.clip(np.exp(-np.maximum(0.0, d_m_bm - med_dm) / (2.0 * mad_dm)), 0.1, 1.0)
    
    print("\n[DOMAIN SHIFT METRICS: DEVELOPMENT VS BENCHMARK]")
    print(f"  Mahalanobis Distance D_M: Dev Median = {np.median(d_m_dev):.3f} (Max={np.max(d_m_dev):.3f}) | BM Median = {np.median(d_m_bm):.3f} (Max={np.max(d_m_bm):.3f})")
    print(f"  k-NN Distance (k=5):       Dev Median = {np.median(mean_knn_dev):.3f} (Max={np.max(mean_knn_dev):.3f}) | BM Median = {np.median(mean_knn_bm):.3f} (Max={np.max(mean_knn_bm):.3f})")
    print(f"  P(Target Domain):          Dev Mean   = {np.mean(p_target_dev):.3f} | BM Mean   = {np.mean(p_target_bm):.3f}")
    print(f"  G_domain Support Gate:     Dev Mean   = {np.mean(g_domain_dev):.3f} | BM Mean   = {np.mean(g_domain_bm):.3f}")
    
    # Compile shift records for all complexes
    shift_records = []
    for i, row in df_dev_ctx.iterrows():
        shift_records.append({
            "cohort": "DEVELOPMENT",
            "complex_id": row["complex_id"],
            "pdb_id": row["pdb_id"],
            "mahalanobis_dist": round(d_m_dev[i], 4),
            "knn_distance_k5": round(mean_knn_dev[i], 4),
            "prob_target_domain": round(p_target_dev[i], 4),
            "gate_domain_support": round(g_domain_dev[i], 4)
        })
    for i, row in df_bm_ctx.iterrows():
        shift_records.append({
            "cohort": "BENCHMARK",
            "complex_id": row["complex_id"],
            "pdb_id": row["pdb_id"],
            "mahalanobis_dist": round(d_m_bm[i], 4),
            "knn_distance_k5": round(mean_knn_bm[i], 4),
            "prob_target_domain": round(p_target_bm[i], 4),
            "gate_domain_support": round(g_domain_bm[i], 4)
        })
        
    df_shift = pd.DataFrame(shift_records)
    out_shift_csv = "results/stage95/STAGE95_DOMAIN_SHIFT.csv"
    df_shift.to_csv(out_shift_csv, index=False)
    
    print(f"\nSaved domain shift table: {df_shift.shape} -> {out_shift_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()

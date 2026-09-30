"""
17_joint_delta_matrix.py
Assembles the complete Joint WT->MUT Delta & Perturbation Feature Matrix:
  - Covers all training pool (protein & DNA) and benchmark mutations
  - Captures directional MUT - WT structural, energetic, and topological changes
  - Computes joint coupling interaction terms
  - Saves to data/unified_2026/stage2/joint_delta/joint_delta_features.parquet & .csv
"""

import os
import sys
import pandas as pd
import numpy as np

def assemble_joint_delta_matrix():
    print("=== [STAGE 2 - STEP 17] Assembling Joint WT->MUT Delta Feature Matrix ===")
    out_dir = "data/unified_2026/stage2/joint_delta"
    os.makedirs(out_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    clean_pool["is_benchmark"] = False
    
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    bench_sub = pd.DataFrame({
        "mutation_id": [f"BENCH_{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}" for _, r in bench_df.iterrows()],
        "complex_id": [f"COMPLEX_{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_BENCH" for _, r in bench_df.iterrows()],
        "pdb_id": bench_df["PDB"].str.strip().str.upper(),
        "chain_id": bench_df["Dataset_Chain"].str.strip(),
        "mutation_type": "protein_single_point",
        "wt_entity": bench_df["Dataset_WT"].str.strip(),
        "pos": bench_df["Position"].astype(int),
        "mut_entity": bench_df["Dataset_Mutant"].str.strip(),
        "normalized_ddg_median": bench_df["DeltaDeltaG"].astype(float),
        "is_benchmark": True
    })
    
    base_df = pd.concat([clean_pool, bench_sub], ignore_index=True).drop_duplicates(subset=["mutation_id"])
    print(f"Base mutations for joint delta matrix: {len(base_df)}")
    
    # 1. Load Graph Differences
    diff_path = "data/unified_2026/stage2/graphs/graph_difference_features.parquet"
    if os.path.exists(diff_path):
        df_diff = pd.read_parquet(diff_path)
        drop_cols = [c for c in df_diff.columns if c in base_df.columns and c != "mutation_id"]
        df_diff = df_diff.drop(columns=drop_cols)
        base_df = base_df.merge(df_diff, on="mutation_id", how="left")
        print(f"  [+] Merged graph differences: {df_diff.shape[1]-1} feature columns")
        
    # 2. Load Contact Changes
    contact_path = "data/unified_2026/stage2/graphs/contact_change_features.parquet"
    if os.path.exists(contact_path):
        df_contact = pd.read_parquet(contact_path)
        drop_cols = [c for c in df_contact.columns if c in base_df.columns and c != "mutation_id"]
        df_contact = df_contact.drop(columns=drop_cols)
        base_df = base_df.merge(df_contact, on="mutation_id", how="left")
        print(f"  [+] Merged contact changes: {df_contact.shape[1]-1} feature columns")
        
    # 3. Load Energy Decompositions
    energy_path = "data/unified_2026/stage2/energies/energy_decomposition_features.parquet"
    if os.path.exists(energy_path):
        df_energy = pd.read_parquet(energy_path)
        drop_cols = [c for c in df_energy.columns if c in base_df.columns and c != "mutation_id"]
        df_energy = df_energy.drop(columns=drop_cols)
        base_df = base_df.merge(df_energy, on="mutation_id", how="left")
        print(f"  [+] Merged energy decompositions: {df_energy.shape[1]-1} feature columns")
        
    # 4. Load Topology Features
    topo_path = "data/unified_2026/stage2/topology/mutation_topology_features.parquet"
    if os.path.exists(topo_path):
        df_topo = pd.read_parquet(topo_path)
        drop_cols = [c for c in df_topo.columns if c in base_df.columns and c != "mutation_id"]
        df_topo = df_topo.drop(columns=drop_cols)
        base_df = base_df.merge(df_topo, on="mutation_id", how="left")
        print(f"  [+] Merged topology features: {df_topo.shape[1]-1} feature columns")
        
    # 5. Load Biophysical Features
    bio_path = "data/unified_2026/stage2/energies/biophysical_features.parquet"
    if os.path.exists(bio_path):
        df_bio = pd.read_parquet(bio_path)
        drop_cols = [c for c in df_bio.columns if c in base_df.columns and c != "mutation_id"]
        df_bio = df_bio.drop(columns=drop_cols)
        base_df = base_df.merge(df_bio, on="mutation_id", how="left")
        print(f"  [+] Merged biophysical features: {df_bio.shape[1]-1} feature columns")
        
    # 6. Load Mutant Structure Quality
    mut_qual_path = "data/unified_2026/stage2/structures/mutant_quality_catalog.parquet"
    if os.path.exists(mut_qual_path):
        df_qual = pd.read_parquet(mut_qual_path)
        drop_cols = [c for c in df_qual.columns if c in base_df.columns and c != "mutation_id"]
        df_qual = df_qual.drop(columns=drop_cols)
        base_df = base_df.merge(df_qual, on="mutation_id", how="left")
        print(f"  [+] Merged mutant quality features: {df_qual.shape[1]-1} feature columns")
        
    # Fill numeric NaNs
    numeric_cols = base_df.select_dtypes(include=[np.number]).columns
    base_df[numeric_cols] = base_df[numeric_cols].fillna(0.0)
    
    # Compute cross-coupling interaction terms
    if "bio_delta_charge" in base_df.columns and "topo_dist_to_interface_A" in base_df.columns:
        base_df["coupling_charge_div_dist"] = base_df["bio_delta_charge"] / (base_df["topo_dist_to_interface_A"] + 1.0)
    if "bio_delta_volume" in base_df.columns and "topo_interface_contact_density" in base_df.columns:
        base_df["coupling_volume_x_density"] = base_df["bio_delta_volume"] * base_df["topo_interface_contact_density"]
    if "delta_clash_score" in base_df.columns and "topo_local_coordination_num" in base_df.columns:
        base_df["coupling_clash_x_coord"] = base_df["delta_clash_score"] * base_df["topo_local_coordination_num"]
        
    out_parquet = f"{out_dir}/joint_delta_features.parquet"
    out_csv = f"{out_dir}/joint_delta_features.csv"
    base_df.to_parquet(out_parquet, index=False)
    base_df.to_csv(out_csv, index=False)
    
    print(f"Successfully assembled joint delta matrix: {out_parquet}")
    print(f"  - Total rows: {len(base_df)}")
    print(f"  - Total feature columns: {base_df.shape[1]}\n")
    return base_df

if __name__ == "__main__":
    assemble_joint_delta_matrix()

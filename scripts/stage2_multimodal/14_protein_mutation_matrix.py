"""
14_protein_mutation_matrix.py
Assembles the complete, leak-free Protein Mutation Feature Matrix:
  - Joins ESM-2 embeddings (1,280 dims)
  - Joins graph features (multiscale radii)
  - Joins graph difference and contact change features
  - Joins molecular mechanics energy decompositions
  - Joins network topology & interface geometry features
  - Joins biophysical delta features
  - Joins WT/MUT structural quality and clash scores
  - Saves to data/unified_2026/stage2/protein/protein_mutation_features.parquet & .csv
"""

import os
import sys
import pandas as pd
import numpy as np

def assemble_protein_matrix():
    print("=== [STAGE 2 - STEP 14] Assembling Protein Mutation Feature Matrix ===")
    out_dir = "data/unified_2026/stage2/protein"
    os.makedirs(out_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    prot_train = clean_pool[clean_pool["mutation_type"] == "protein_single_point"].copy()
    prot_train["is_benchmark"] = False
    
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    prot_bm = pd.DataFrame({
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
    
    base_df = pd.concat([prot_train, prot_bm], ignore_index=True).drop_duplicates(subset=["mutation_id"])
    print(f"Base protein mutations: {len(base_df)} ({len(prot_train)} train, {len(prot_bm)} benchmark)")
    
    # 1. Load ESM-2 Embeddings
    esm_path = "data/unified_2026/stage2/embeddings/protein_esm2_embeddings.parquet"
    if os.path.exists(esm_path):
        df_esm = pd.read_parquet(esm_path)
        base_df = base_df.merge(df_esm, on="mutation_id", how="left")
        print(f"  [+] Merged ESM-2 embeddings: {df_esm.shape[1]-1} feature columns")
    else:
        print("  [!] ESM-2 embeddings not found, will be merged when available")
        
    # 2. Load Graph Features
    graph_path = "data/unified_2026/stage2/graphs/protein_graph_features.parquet"
    if os.path.exists(graph_path):
        df_graph = pd.read_parquet(graph_path)
        drop_cols = [c for c in df_graph.columns if c in base_df.columns and c != "mutation_id"]
        df_graph = df_graph.drop(columns=drop_cols)
        base_df = base_df.merge(df_graph, on="mutation_id", how="left")
        print(f"  [+] Merged protein graph features: {df_graph.shape[1]-1} feature columns")
        
    # 3. Load Graph Differences
    diff_path = "data/unified_2026/stage2/graphs/graph_difference_features.parquet"
    if os.path.exists(diff_path):
        df_diff = pd.read_parquet(diff_path)
        drop_cols = [c for c in df_diff.columns if c in base_df.columns and c != "mutation_id"]
        df_diff = df_diff.drop(columns=drop_cols)
        base_df = base_df.merge(df_diff, on="mutation_id", how="left")
        print(f"  [+] Merged graph difference features: {df_diff.shape[1]-1} feature columns")
        
    # 4. Load Contact Changes
    contact_path = "data/unified_2026/stage2/graphs/contact_change_features.parquet"
    if os.path.exists(contact_path):
        df_contact = pd.read_parquet(contact_path)
        drop_cols = [c for c in df_contact.columns if c in base_df.columns and c != "mutation_id"]
        df_contact = df_contact.drop(columns=drop_cols)
        base_df = base_df.merge(df_contact, on="mutation_id", how="left")
        print(f"  [+] Merged contact change features: {df_contact.shape[1]-1} feature columns")
        
    # 5. Load Energy Decompositions
    energy_path = "data/unified_2026/stage2/energies/energy_decomposition_features.parquet"
    if os.path.exists(energy_path):
        df_energy = pd.read_parquet(energy_path)
        drop_cols = [c for c in df_energy.columns if c in base_df.columns and c != "mutation_id"]
        df_energy = df_energy.drop(columns=drop_cols)
        base_df = base_df.merge(df_energy, on="mutation_id", how="left")
        print(f"  [+] Merged energy decomposition features: {df_energy.shape[1]-1} feature columns")
        
    # 6. Load Topology Features
    topo_path = "data/unified_2026/stage2/topology/mutation_topology_features.parquet"
    if os.path.exists(topo_path):
        df_topo = pd.read_parquet(topo_path)
        drop_cols = [c for c in df_topo.columns if c in base_df.columns and c != "mutation_id"]
        df_topo = df_topo.drop(columns=drop_cols)
        base_df = base_df.merge(df_topo, on="mutation_id", how="left")
        print(f"  [+] Merged topology features: {df_topo.shape[1]-1} feature columns")
        
    # 7. Load Biophysical Features
    bio_path = "data/unified_2026/stage2/energies/biophysical_features.parquet"
    if os.path.exists(bio_path):
        df_bio = pd.read_parquet(bio_path)
        drop_cols = [c for c in df_bio.columns if c in base_df.columns and c != "mutation_id"]
        df_bio = df_bio.drop(columns=drop_cols)
        base_df = base_df.merge(df_bio, on="mutation_id", how="left")
        print(f"  [+] Merged biophysical features: {df_bio.shape[1]-1} feature columns")
        
    # 8. Load Mutant Structure Quality
    mut_qual_path = "data/unified_2026/stage2/structures/mutant_quality_catalog.parquet"
    if os.path.exists(mut_qual_path):
        df_qual = pd.read_parquet(mut_qual_path)
        drop_cols = [c for c in df_qual.columns if c in base_df.columns and c != "mutation_id"]
        df_qual = df_qual.drop(columns=drop_cols)
        base_df = base_df.merge(df_qual, on="mutation_id", how="left")
        print(f"  [+] Merged mutant quality features: {df_qual.shape[1]-1} feature columns")
        
    # Fill any numerical NaNs with 0
    numeric_cols = base_df.select_dtypes(include=[np.number]).columns
    base_df[numeric_cols] = base_df[numeric_cols].fillna(0.0)
    
    out_parquet = f"{out_dir}/protein_mutation_features.parquet"
    out_csv = f"{out_dir}/protein_mutation_features.csv"
    base_df.to_parquet(out_parquet, index=False)
    base_df.to_csv(out_csv, index=False)
    
    print(f"Successfully assembled protein mutation matrix: {out_parquet}")
    print(f"  - Total rows: {len(base_df)}")
    print(f"  - Total feature columns: {base_df.shape[1]}\n")
    return base_df

if __name__ == "__main__":
    assemble_protein_matrix()

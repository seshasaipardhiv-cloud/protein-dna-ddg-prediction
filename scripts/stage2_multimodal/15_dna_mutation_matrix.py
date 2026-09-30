"""
15_dna_mutation_matrix.py
Assembles the complete DNA Mutation / Base-Pair Mutation Feature Matrix:
  - Joins DNA sequence & helical geometry embeddings (256 dims)
  - Joins DNA duplex graph features (Watson-Crick pairing, stacking)
  - Joins graph difference and contact change features
  - Joins molecular mechanics energy decompositions
  - Joins network topology & interface geometry features
  - Joins biophysical delta features (groove donor/acceptor, transversion)
  - Joins WT/MUT structural quality and clash scores
  - Saves to data/unified_2026/stage2/dna/dna_mutation_features.parquet & .csv
"""

import os
import sys
import pandas as pd
import numpy as np

def assemble_dna_matrix():
    print("=== [STAGE 2 - STEP 15] Assembling DNA Mutation Feature Matrix ===")
    out_dir = "data/unified_2026/stage2/dna"
    os.makedirs(out_dir, exist_ok=True)
    
    dna_gold = pd.read_parquet("data/unified_2026/stage1_1/dna_mutations_gold.parquet")
    silver = pd.read_parquet("data/unified_2026/stage1_1/mutations_silver.parquet")
    dna_silver = silver[silver["mutation_type"] == "dna_single_base_pair"]
    dna_df = pd.concat([dna_gold, dna_silver], ignore_index=True).drop_duplicates(subset=["mutation_id"])
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    dna_df["in_clean_train_pool"] = dna_df["mutation_id"].isin(set(clean_pool["mutation_id"]))
    dna_df["is_benchmark"] = False
    print(f"Base DNA mutations: {len(dna_df)} ({dna_df['in_clean_train_pool'].sum()} in canonical clean pool)")
    
    # 1. Load DNA Sequence Embeddings
    dna_seq_path = "data/unified_2026/stage2/embeddings/dna_sequence_embeddings.parquet"
    if os.path.exists(dna_seq_path):
        df_dna_seq = pd.read_parquet(dna_seq_path)
        dna_df = dna_df.merge(df_dna_seq, on="mutation_id", how="left")
        print(f"  [+] Merged DNA sequence & geometry embeddings: {df_dna_seq.shape[1]-1} feature columns")
    else:
        print("  [!] DNA sequence embeddings not found, will be merged when available")
        
    # 2. Load DNA Graph Features
    graph_path = "data/unified_2026/stage2/graphs/dna_graph_features.parquet"
    if os.path.exists(graph_path):
        df_graph = pd.read_parquet(graph_path)
        drop_cols = [c for c in df_graph.columns if c in dna_df.columns and c != "mutation_id"]
        df_graph = df_graph.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_graph, on="mutation_id", how="left")
        print(f"  [+] Merged DNA graph features: {df_graph.shape[1]-1} feature columns")
        
    # 3. Load Graph Differences
    diff_path = "data/unified_2026/stage2/graphs/graph_difference_features.parquet"
    if os.path.exists(diff_path):
        df_diff = pd.read_parquet(diff_path)
        drop_cols = [c for c in df_diff.columns if c in dna_df.columns and c != "mutation_id"]
        df_diff = df_diff.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_diff, on="mutation_id", how="left")
        print(f"  [+] Merged graph difference features: {df_diff.shape[1]-1} feature columns")
        
    # 4. Load Contact Changes
    contact_path = "data/unified_2026/stage2/graphs/contact_change_features.parquet"
    if os.path.exists(contact_path):
        df_contact = pd.read_parquet(contact_path)
        drop_cols = [c for c in df_contact.columns if c in dna_df.columns and c != "mutation_id"]
        df_contact = df_contact.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_contact, on="mutation_id", how="left")
        print(f"  [+] Merged contact change features: {df_contact.shape[1]-1} feature columns")
        
    # 5. Load Energy Decompositions
    energy_path = "data/unified_2026/stage2/energies/energy_decomposition_features.parquet"
    if os.path.exists(energy_path):
        df_energy = pd.read_parquet(energy_path)
        drop_cols = [c for c in df_energy.columns if c in dna_df.columns and c != "mutation_id"]
        df_energy = df_energy.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_energy, on="mutation_id", how="left")
        print(f"  [+] Merged energy decomposition features: {df_energy.shape[1]-1} feature columns")
        
    # 6. Load Topology Features
    topo_path = "data/unified_2026/stage2/topology/mutation_topology_features.parquet"
    if os.path.exists(topo_path):
        df_topo = pd.read_parquet(topo_path)
        drop_cols = [c for c in df_topo.columns if c in dna_df.columns and c != "mutation_id"]
        df_topo = df_topo.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_topo, on="mutation_id", how="left")
        print(f"  [+] Merged topology features: {df_topo.shape[1]-1} feature columns")
        
    # 7. Load Biophysical Features
    bio_path = "data/unified_2026/stage2/energies/biophysical_features.parquet"
    if os.path.exists(bio_path):
        df_bio = pd.read_parquet(bio_path)
        drop_cols = [c for c in df_bio.columns if c in dna_df.columns and c != "mutation_id"]
        df_bio = df_bio.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_bio, on="mutation_id", how="left")
        print(f"  [+] Merged biophysical features: {df_bio.shape[1]-1} feature columns")
        
    # 8. Load Mutant Structure Quality
    mut_qual_path = "data/unified_2026/stage2/structures/mutant_quality_catalog.parquet"
    if os.path.exists(mut_qual_path):
        df_qual = pd.read_parquet(mut_qual_path)
        drop_cols = [c for c in df_qual.columns if c in dna_df.columns and c != "mutation_id"]
        df_qual = df_qual.drop(columns=drop_cols)
        dna_df = dna_df.merge(df_qual, on="mutation_id", how="left")
        print(f"  [+] Merged mutant quality features: {df_qual.shape[1]-1} feature columns")
        
    # Fill any numerical NaNs with 0
    numeric_cols = dna_df.select_dtypes(include=[np.number]).columns
    dna_df[numeric_cols] = dna_df[numeric_cols].fillna(0.0)
    
    out_parquet = f"{out_dir}/dna_mutation_features.parquet"
    out_csv = f"{out_dir}/dna_mutation_features.csv"
    dna_df.to_parquet(out_parquet, index=False)
    dna_df.to_csv(out_csv, index=False)
    
    print(f"Successfully assembled DNA mutation matrix: {out_parquet}")
    print(f"  - Total rows: {len(dna_df)}")
    print(f"  - Total feature columns: {dna_df.shape[1]}\n")
    return dna_df

if __name__ == "__main__":
    assemble_dna_matrix()

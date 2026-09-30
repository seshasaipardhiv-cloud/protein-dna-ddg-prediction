"""
17_build_split_manifests.py
Generates comprehensive evaluation manifests (Splits A through I)
and literature reproduction manifests (SAMPDI-3D, PNBACE, PDA-MutPred, PDA-Pred).
Strictly prevents leakage and preserves benchmark holdout isolation.
"""

import os
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

def build_split_manifests():
    print("=== [STEP 17] Building Comprehensive Evaluation & Literature Manifests ===")
    
    manifest_dir = "data/unified_2026/manifests"
    os.makedirs(manifest_dir, exist_ok=True)

    clean_pool_path = "data/unified_2026/canonical_clean_train_pool.csv"
    if not os.path.exists(clean_pool_path):
        raise FileNotFoundError(f"Missing {clean_pool_path}; run 18_audit_benchmark_leakage.py first.")
    
    df = pd.read_csv(clean_pool_path)
    print(f"Loaded {len(df)} canonical clean mutations across {df['pdb_id'].nunique()} PDB complexes.")

    # Load sequence clusters and structure clusters
    seq_cl_path = "data/unified_2026/protein_sequence_clusters.csv"
    struct_cl_path = "data/unified_2026/structure_clusters.csv"

    seq_df = pd.read_csv(seq_cl_path) if os.path.exists(seq_cl_path) else pd.DataFrame()
    struct_df = pd.read_csv(struct_cl_path) if os.path.exists(struct_cl_path) else pd.DataFrame()

    if not seq_df.empty:
        df = df.merge(seq_df[["pdb_id", "cluster_90", "cluster_70", "cluster_40"]].drop_duplicates(), on="pdb_id", how="left")
        df["cluster_70"] = df["cluster_70"].fillna("CL_70_SINGLETON")
        df["cluster_40"] = df["cluster_40"].fillna("CL_40_SINGLETON")
    else:
        df["cluster_70"] = df["pdb_id"]
        df["cluster_40"] = df["pdb_id"]

    if not struct_df.empty:
        df = df.merge(struct_df[["pdb_id", "structural_cluster_id"]].drop_duplicates(), on="pdb_id", how="left")
        df["structural_cluster_id"] = df["structural_cluster_id"].fillna("STRUCT_CL_SINGLETON")
    else:
        df["structural_cluster_id"] = df["pdb_id"]

    # --- SPLIT A: Random Mutation Split (5-fold CV) ---
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    df["split_a_fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        df.loc[val_idx, "split_a_fold"] = fold
    df[["canonical_mutation_key", "pdb_id", "mutation_class", "split_a_fold"]].to_csv(
        os.path.join(manifest_dir, "split_a_random_5fold.csv"), index=False)

    # --- SPLIT B: PDB GroupKFold (5-fold CV) ---
    gkf = GroupKFold(n_splits=5)
    df["split_b_fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["pdb_id"])):
        df.loc[val_idx, "split_b_fold"] = fold
    df[["canonical_mutation_key", "pdb_id", "mutation_class", "split_b_fold"]].to_csv(
        os.path.join(manifest_dir, "split_b_pdb_groupkfold_5fold.csv"), index=False)

    # --- SPLIT C: Sequence-Cluster Grouped (70% and 40%) ---
    df["split_c_fold_70"] = -1
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["cluster_70"])):
        df.loc[val_idx, "split_c_fold_70"] = fold

    df["split_c_fold_40"] = -1
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["cluster_40"])):
        df.loc[val_idx, "split_c_fold_40"] = fold
    df[["canonical_mutation_key", "pdb_id", "cluster_70", "split_c_fold_70", "cluster_40", "split_c_fold_40"]].to_csv(
        os.path.join(manifest_dir, "split_c_seq_cluster_grouped.csv"), index=False)

    # --- SPLIT D: Whole-Complex Structural Grouped ---
    df["split_d_fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["structural_cluster_id"])):
        df.loc[val_idx, "split_d_fold"] = fold
    df[["canonical_mutation_key", "pdb_id", "structural_cluster_id", "split_d_fold"]].to_csv(
        os.path.join(manifest_dir, "split_d_struct_cluster_grouped.csv"), index=False)

    # --- SPLIT E: Cross-Database Zero-Shot ---
    # Train = All canonical clean pool (1,300 mutations), Test = Sacred 976 frozen benchmark
    bench = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    bench_records = []
    for _, r in bench.iterrows():
        bench_records.append({
            "canonical_mutation_key": f"P_{r['PDB'].upper().strip()}_{r['PDB_Chain'].strip()}_{r['Dataset_WT'].strip()}{r['Position']}{r['Dataset_Mutant'].strip()}",
            "pdb_id": r['PDB'].upper().strip(),
            "partition": "TEST_FROZEN_BENCHMARK_976",
            "normalized_ddg": float(r["DeltaDeltaG"])
        })
    clean_records = []
    for _, r in df.iterrows():
        clean_records.append({
            "canonical_mutation_key": r["canonical_mutation_key"],
            "pdb_id": r["pdb_id"],
            "partition": "TRAIN_CANONICAL_EXTERNAL_1300",
            "normalized_ddg": float(r["normalized_ddg_median"])
        })
    split_e_df = pd.DataFrame(clean_records + bench_records)
    split_e_df.to_csv(os.path.join(manifest_dir, "split_e_cross_database_zero_shot.csv"), index=False)

    # --- SPLIT F: Time / Provenance Holdout ---
    struct_reg = pd.read_csv("data/unified_2026/structure_registry.csv")
    df = df.merge(struct_reg[["pdb_id", "deposition_date"]].drop_duplicates(), on="pdb_id", how="left")
    df["deposition_year"] = df["deposition_date"].apply(lambda x: int(str(x).split("-")[0]) if str(x)[:4].isdigit() else 2015)
    df["split_f_partition"] = df["deposition_year"].apply(lambda yr: "TEST_RECENT_HOLDOUT" if yr >= 2018 else "TRAIN_HISTORICAL")
    df[["canonical_mutation_key", "pdb_id", "deposition_year", "split_f_partition"]].to_csv(
        os.path.join(manifest_dir, "split_f_time_holdout.csv"), index=False)

    # --- SPLIT G: Protein Mutation Only ---
    df[df["mutation_class"] == "protein"].to_csv(os.path.join(manifest_dir, "split_g_protein_mutation_only.csv"), index=False)

    # --- SPLIT H: DNA Mutation Only ---
    df[df["mutation_class"] == "dna"].to_csv(os.path.join(manifest_dir, "split_h_dna_mutation_only.csv"), index=False)

    # --- SPLIT I: Unified Protein + DNA Mutation ---
    df.to_csv(os.path.join(manifest_dir, "split_i_unified_protein_dna.csv"), index=False)

    print("Generated evaluation manifests Splits A through I.")

    # --- LITERATURE REPRODUCTION MANIFESTS ---
    print("Building literature reproduction manifests...")
    all_obs = pd.read_csv("data/unified_2026/mutation_observations.csv")

    # 1. SAMPDI S596 and D502
    all_obs[all_obs["source_id"] == "SAMPDI_3Dv2_PROTEIN"].to_csv(os.path.join(manifest_dir, "lit_sampdi_s596.csv"), index=False)
    all_obs[all_obs["source_id"] == "SAMPDI_3Dv2_DNA"].to_csv(os.path.join(manifest_dir, "lit_sampdi_d502.csv"), index=False)

    # 2. PNBACE cohorts
    all_obs[all_obs["dataset_name"].str.contains("PNBACE_T206", na=False)].to_csv(os.path.join(manifest_dir, "lit_pnbace_t206.csv"), index=False)
    all_obs[all_obs["dataset_name"].str.contains("PNBACE_T227", na=False)].to_csv(os.path.join(manifest_dir, "lit_pnbace_t227.csv"), index=False)
    all_obs[all_obs["dataset_name"].str.contains("MPD48", na=False)].to_csv(os.path.join(manifest_dir, "lit_pnbace_mpd48.csv"), index=False)

    # 3. PDA-MutPred cohorts
    pda_df = pd.read_csv("data/unified_2026/ingested_pda_mutpred.csv")
    pda_df[pda_df["pda_cohort"] == "PDA_MUTPRED_TRAIN"].to_csv(os.path.join(manifest_dir, "lit_pda_mutpred_train.csv"), index=False)
    pda_df[pda_df["pda_cohort"] == "PDA_MUTPRED_BLIND_TEST"].to_csv(os.path.join(manifest_dir, "lit_pda_mutpred_blind.csv"), index=False)
    pda_df[pda_df["pda_cohort"] == "PDA_MUTPRED_EXTERNAL_TEST"].to_csv(os.path.join(manifest_dir, "lit_pda_mutpred_external.csv"), index=False)

    # 4. PDA-Pred 391 WT Affinity
    pd.read_csv("data/unified_2026/ingested_pda_pred_affinity.csv").to_csv(os.path.join(manifest_dir, "lit_pda_pred_391_affinity.csv"), index=False)

    print(f"All evaluation and literature manifests saved in {manifest_dir}.\n")
    return df


if __name__ == "__main__":
    build_split_manifests()

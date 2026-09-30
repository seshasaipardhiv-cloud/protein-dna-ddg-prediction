"""
08_build_stage1_1_manifests.py
Rebuilds all evaluation split manifests and literature reproduction splits
from the canonical Stage 1.1 reconciled dataset.
Every split references immutable mutation_id / complex_id.
Adds critical diagnostic splits:
  bench_protein_only.csv
  bench_dna_only.csv
  bench_unified_mutation.csv
  bench_interaction_only.csv
  holdout_cross_modality_protein_to_dna.csv
  holdout_cross_modality_dna_to_protein.csv
Saves to data/unified_2026/stage1_1/manifests/.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold

def build_manifests():
    print("=== [STAGE 1.1 - STEP 08] Rebuilding Evaluation Split Manifests ===")
    out_dir = "data/unified_2026/stage1_1/manifests"
    os.makedirs(out_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    inter = pd.read_parquet("data/unified_2026/stage1_1/protein_dna_interactions.parquet")
    obs = pd.read_parquet("data/unified_2026/stage1_1/mutation_observations.parquet")
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    
    print(f"Loaded {len(clean_pool)} clean pool mutations and {len(inter)} interaction complexes.")
    
    # 1. Split A: Random 5-fold CV
    kf = KFold(n_splits=5, shuffle=True, random_state=2026)
    split_a = clean_pool[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].copy()
    split_a["fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(kf.split(split_a)):
        split_a.iloc[val_idx, split_a.columns.get_loc("fold")] = fold
    split_a.to_csv(f"{out_dir}/split_a_random_5fold.csv", index=False)
    print(f"Saved Split A (Random 5-fold, n={len(split_a)})")
    
    # 2. Split B: PDB GroupKFold 5-fold CV (Primary in-domain split)
    gkf = GroupKFold(n_splits=5)
    split_b = clean_pool[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].copy()
    split_b["fold"] = -1
    for fold, (train_idx, val_idx) in enumerate(gkf.split(split_b, groups=split_b["pdb_id"])):
        split_b.iloc[val_idx, split_b.columns.get_loc("fold")] = fold
    split_b.to_csv(f"{out_dir}/split_b_pdb_groupkfold_5fold.csv", index=False)
    print(f"Saved Split B (PDB GroupKFold 5-fold, n={len(split_b)}, PDBs={split_b['pdb_id'].nunique()})")
    
    # 3. Split C: Sequence-Cluster Grouped Holdouts (90, 80, 70, 60, 40)
    seq_df = pd.read_csv("data/unified_2026/protein_sequence_clusters.csv")
    for thresh in [90, 80, 70, 60, 40]:
        col = f"cluster_{thresh}"
        c_map = seq_df.set_index("pdb_id")[col].to_dict() if col in seq_df.columns else {}
        split_c = clean_pool[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].copy()
        split_c["sequence_cluster_id"] = split_c["pdb_id"].apply(lambda p: str(c_map.get(p.upper(), f"SEQ_{p.upper()}")))
        split_c.to_csv(f"{out_dir}/split_c_seq_{thresh}.csv", index=False)
    print(f"Saved Split C (Sequence cluster holdouts 90, 80, 70, 60, 40)")
    
    # 4. Split D: Structure-Cluster Grouped Holdout
    st_df = pd.read_csv("data/unified_2026/structure_clusters.csv")
    st_map = st_df.set_index("pdb_id")["structural_cluster_id"].to_dict() if "structural_cluster_id" in st_df.columns else {}
    split_d = clean_pool[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].copy()
    split_d["structural_cluster_id"] = split_d["pdb_id"].apply(lambda p: str(st_map.get(p.upper(), f"STR_{p.upper()}")))
    split_d.to_csv(f"{out_dir}/split_d_structure_group.csv", index=False)
    print(f"Saved Split D (Structure-cluster holdout, n={len(split_d)})")
    
    # 5. Split E: Cross-Database Zero-Shot
    bench_records = []
    for idx, r in bench_df.iterrows():
        p = r["PDB"].upper().strip()
        ch = r["Dataset_Chain"].strip()
        wt = r["Dataset_WT"].strip()
        pos = r["Position"]
        mut = r["Dataset_Mutant"].strip()
        bench_records.append({
            "mutation_id": f"BENCH_{p}_{ch}_{wt}{pos}{mut}",
            "complex_id": f"COMPLEX_{p}_{ch}_BENCH",
            "pdb_id": p,
            "mutation_canonical": f"{wt}{pos}{mut}",
            "mutation_type": "protein_single_point",
            "normalized_ddg": -1.0 * float(r["DeltaDeltaG"]), # Sacred sign convention
            "partition": "TEST_ZERO_SHOT"
        })
    bench_sub = pd.DataFrame(bench_records)
    train_sub = clean_pool[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].rename(columns={"normalized_ddg_median": "normalized_ddg"}).assign(partition="TRAIN_CANONICAL")
    split_e = pd.concat([train_sub, bench_sub], ignore_index=True)
    split_e.to_csv(f"{out_dir}/split_e_zero_shot.csv", index=False)
    print(f"Saved Split E (Zero-shot cross-database: Train={len(train_sub)}, Test={len(bench_sub)})")
    
    # 6. Split F: Time Holdout (Pre-2018 vs Post-2018)
    structs = pd.read_parquet("data/unified_2026/stage1_1/structure_registry.parquet").set_index("pdb_id")["deposition_date"].to_dict()
    split_f = clean_pool[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].copy()
    def get_year(p):
        d = str(structs.get(p.upper(), "2015-01-01"))
        try:
            return int(d[:4])
        except:
            return 2015
    split_f["deposition_year"] = split_f["pdb_id"].apply(get_year)
    split_f["time_partition"] = split_f["deposition_year"].apply(lambda y: "TRAIN_PRE_2018" if y < 2018 else "TEST_POST_2018")
    split_f.to_csv(f"{out_dir}/split_f_time_holdout.csv", index=False)
    print(f"Saved Split F (Time holdout: Pre-2018={(split_f['time_partition']=='TRAIN_PRE_2018').sum()}, Post-2018={(split_f['time_partition']=='TEST_POST_2018').sum()})")
    
    # 7. Split G, H, I: Modality Subsets
    split_g = clean_pool[clean_pool["mutation_type"] == "protein_single_point"].copy()
    split_g.to_csv(f"{out_dir}/split_g_protein_only.csv", index=False)
    
    split_h = clean_pool[clean_pool["mutation_type"] == "dna_single_base_pair"].copy()
    split_h.to_csv(f"{out_dir}/split_h_dna_only.csv", index=False)
    
    split_i = clean_pool.copy()
    split_i.to_csv(f"{out_dir}/split_i_unified.csv", index=False)
    print(f"Saved Split G (Protein only, n={len(split_g)}), Split H (DNA only, n={len(split_h)}), Split I (Unified, n={len(split_i)})")
    
    # 8. Critical Diagnostic Benchmarks
    # A. bench_protein_only.csv: Sacred 976 frozen benchmark
    bench_sub.to_csv(f"{out_dir}/bench_protein_only.csv", index=False)
    
    # B. bench_dna_only.csv: The 500 gold DNA mutations
    dna_gold = pd.read_parquet("data/unified_2026/stage1_1/dna_mutations_gold.parquet")
    bench_dna = dna_gold[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]].copy()
    bench_dna.to_csv(f"{out_dir}/bench_dna_only.csv", index=False)
    
    # C. bench_unified_mutation.csv: All 1320 Gold mutations (820 protein + 500 DNA)
    prot_gold = pd.read_parquet("data/unified_2026/stage1_1/protein_mutations_gold.parquet")
    bench_unified = pd.concat([
        prot_gold[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]],
        dna_gold[["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "mutation_type", "normalized_ddg_median"]]
    ], ignore_index=True)
    bench_unified.to_csv(f"{out_dir}/bench_unified_mutation.csv", index=False)
    
    # D. bench_interaction_only.csv: 391 affinity complexes
    bench_inter = inter[inter["has_affinity_label"]][["interaction_id", "complex_id", "pdb_id", "protein_chain_set", "dna_chain_set", "experimental_dg_kcal_mol"]].copy()
    bench_inter.to_csv(f"{out_dir}/bench_interaction_only.csv", index=False)
    
    # E. Cross-Modality Holdouts
    # Holdout 1: Train protein + interaction; Test DNA
    train_p_int = pd.concat([
        split_g[["mutation_id", "complex_id", "pdb_id", "mutation_type"]].assign(modality="PROTEIN_MUTATION", partition="TRAIN"),
        bench_inter[["interaction_id", "complex_id", "pdb_id"]].rename(columns={"interaction_id": "mutation_id"}).assign(mutation_type="WT_INTERACTION", modality="INTERACTION", partition="TRAIN")
    ], ignore_index=True)
    test_dna = split_h[["mutation_id", "complex_id", "pdb_id", "mutation_type"]].assign(modality="DNA_MUTATION", partition="TEST")
    holdout_p_to_dna = pd.concat([train_p_int, test_dna], ignore_index=True)
    holdout_p_to_dna.to_csv(f"{out_dir}/holdout_cross_modality_protein_to_dna.csv", index=False)
    
    # Holdout 2: Train DNA + interaction; Test Protein
    train_d_int = pd.concat([
        split_h[["mutation_id", "complex_id", "pdb_id", "mutation_type"]].assign(modality="DNA_MUTATION", partition="TRAIN"),
        bench_inter[["interaction_id", "complex_id", "pdb_id"]].rename(columns={"interaction_id": "mutation_id"}).assign(mutation_type="WT_INTERACTION", modality="INTERACTION", partition="TRAIN")
    ], ignore_index=True)
    test_prot = split_g[["mutation_id", "complex_id", "pdb_id", "mutation_type"]].assign(modality="PROTEIN_MUTATION", partition="TEST")
    holdout_d_to_p = pd.concat([train_d_int, test_prot], ignore_index=True)
    holdout_d_to_p.to_csv(f"{out_dir}/holdout_cross_modality_dna_to_protein.csv", index=False)
    
    print(f"Saved diagnostic benchmarks and cross-modality holdouts (P->DNA: Train={len(train_p_int)}, Test={len(test_dna)}; DNA->P: Train={len(train_d_int)}, Test={len(test_prot)})")

    # 9. Literature Reproduction Splits
    lit_dir = out_dir
    # SAMPDI S596 & D502
    obs_s596 = obs[obs["source_id"] == "SAMPDI_3Dv2_PROTEIN"][["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "normalized_label"]].drop_duplicates()
    obs_s596.to_csv(f"{lit_dir}/lit_sampdi_s596.csv", index=False)
    
    obs_d502 = obs[obs["source_id"] == "SAMPDI_3Dv2_DNA"][["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "normalized_label"]].drop_duplicates()
    obs_d502.to_csv(f"{lit_dir}/lit_sampdi_d502.csv", index=False)
    
    # PNBACE
    obs_pnbace = obs[obs["source_id"].str.startswith("PNBACE")][["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "normalized_label"]].drop_duplicates()
    obs_pnbace.to_csv(f"{lit_dir}/lit_pnbace_all.csv", index=False)
    
    # PDA-MutPred
    obs_pda_mut = obs[obs["source_id"] == "PDA_MUTPRED_2026"][["mutation_id", "complex_id", "pdb_id", "mutation_canonical", "normalized_label"]].drop_duplicates()
    obs_pda_mut.to_csv(f"{lit_dir}/lit_pda_mutpred.csv", index=False)
    
    # PDA-Pred
    inter[inter["has_affinity_label"]][["interaction_id", "complex_id", "pdb_id", "experimental_dg_kcal_mol"]].to_csv(f"{lit_dir}/lit_pda_pred_391_affinity.csv", index=False)
    
    print(f"Saved all literature reproduction manifests to {lit_dir}")
    print(f"Total split files generated: {len(os.listdir(out_dir))}\n")

if __name__ == "__main__":
    build_manifests()

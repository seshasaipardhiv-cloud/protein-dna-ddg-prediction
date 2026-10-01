"""
Stage 79 - Script 01: Master Dataset Catalog
Constructs results/stage79/STAGE79_MASTER_DATASET_CATALOG.csv
Audits every candidate mutation table, external pool, and dynamic asset.
"""
import os
import re
import numpy as np
import pandas as pd

CANDIDATE_DATASETS = [
    # Core unified ecosystem
    "data/unified_2026/mutation_observations.csv",
    "data/unified_2026/mutation_observations_normalized.csv",
    "data/unified_2026/validated_protein_mutations.csv",
    "data/unified_2026/validated_dna_mutations.csv",
    "data/unified_2026/canonical_clean_train_pool.csv",
    "data/unified_2026/mutations_all.csv",
    "data/unified_2026/stage1_1/mutation_observations.csv",
    "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet",
    "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet",
    "data/unified_2026/stage5/stage5_train_pool.parquet",
    "data/unified_2026/stage6/stage6_train_pool.parquet",
    "data/unified_2026/stage2/joint_delta/joint_delta_features.parquet",
    "data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet",
    "data/unified_2026/protein_mutations_gold.csv",
    "data/unified_2026/dna_mutations_gold.csv",
    "data/unified_2026/mutations_silver.csv",
    "data/unified_2026/protein_dna_interactions.csv",
    # Ingested multi-source databases
    "data/unified_2026/ingested_biolip_interactions.csv",
    "data/unified_2026/ingested_dockground_data.csv",
    "data/unified_2026/ingested_pda_mutpred.csv",
    "data/unified_2026/ingested_pda_pred_affinity.csv",
    "data/unified_2026/ingested_pempni_data.csv",
    "data/unified_2026/ingested_pnbace_data.csv",
    "data/unified_2026/ingested_pronab_dna.csv",
    "data/unified_2026/ingested_sampdi_dna_d502.csv",
    "data/unified_2026/ingested_sampdi_protein_s596.csv",
    # Expanded & Literature Assets
    "data/expanded/deduplicated_dna_mutations.csv",
    "data/expanded/expanded_train_pool.csv",
    "data/expanded/raw_deep_pni_dna.csv",
    "data/expanded/raw_nabe_dna.csv",
    "data/expanded/raw_pnbace_dna.csv",
    "data/expanded/unified_raw_dna_mutations.csv",
    "data/expanded/excluded_benchmark_overlap.csv",
    # Processed historical mappings
    "data/processed/mutation_structure_mapping_v2.csv",
    "data/processed/pda_mutpred_feature_matrix.csv",
    "data/processed/dataset_reconciliation.csv",
    # Stage 70-78 baselines
    "data/shared_stage_assets/stage70_aligned_dev.parquet",
    "results/stage77/stage77_state_delta_dev.parquet",
    "results/stage78/stage78_development_only.parquet",
    # Dynamic assets
    "data/unified_2026/stage7/manifests/conformation_registry.parquet",
    "data/unified_2026/stage7/manifests/dynamic_qc.parquet",
    "data/unified_2026/stage7/dynamic_contacts/dynamic_interface_features.parquet",
    "data/unified_2026/stage7/dynamic_energy/dynamic_energy_features.parquet",
    "data/unified_2026/stage8/dna_grooves/dna_groove_features.parquet",
    "data/unified_2026/stage8/electrostatics/electrostatic_features.parquet",
    "data/unified_2026/stage8/hydration/hydration_features.parquet",
    "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet",
    "data/unified_2026/stage9/hydration/water_mediated_network_features.parquet"
]

def normalize_key(pdb, chain, wt, pos, mut):
    p = str(pdb).strip().upper() if pd.notna(pdb) else ""
    c = str(chain).strip().upper() if pd.notna(chain) else "A"
    w = str(wt).strip().upper() if pd.notna(wt) else ""
    m = str(mut).strip().upper() if pd.notna(mut) else ""
    # Extract clean pos
    pos_str = str(pos).strip() if pd.notna(pos) else ""
    return f"{p}_{c}_{w}_{pos_str}_{m}"

def is_dna_mut(wt, mut, mut_type=""):
    w = str(wt).strip().upper()
    m = str(mut).strip().upper()
    mt = str(mut_type).lower()
    if 'dna' in mt:
        # Check if actually protein (e.g., NABE alanine scan mislabelled)
        if w in ['A','C','D','E','F','G','H','I','K','L','M','N','P','Q','R','S','T','V','W','Y'] and len(w) == 1:
            if w not in ['A','C','G','T']:
                return False
        return True
    dna_bases = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'CG', 'GC', 'AT', 'TA'}
    if w in dna_bases and m in dna_bases:
        return True
    return False

def main():
    print("=== Stage 79 - Step 01: Build Master Dataset Catalog ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    # 1. Load Sacred Benchmark Definition
    bm_file = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_file)
    bm_pdbs = set(df_bm['pdb_id'].astype(str).str.strip().str.upper().unique())
    bm_keys = set(normalize_key(r['pdb_id'], r['chain_id'], r['wt_entity'], r['pos'], r['mut_entity']) for _, r in df_bm.iterrows())
    bm_complexes = set(df_bm['complex_id'].astype(str).str.strip().unique())
    print(f"  Loaded Sacred Benchmark: {len(df_bm)} rows, {len(bm_keys)} keys, {len(bm_pdbs)} PDBs, {len(bm_complexes)} complexes.")
    
    catalog_records = []
    
    for path in CANDIDATE_DATASETS:
        if not os.path.exists(path):
            print(f"  [MISSING] {path}")
            continue
            
        try:
            if path.endswith('.parquet'):
                df = pd.read_parquet(path)
            elif path.endswith('.csv'):
                df = pd.read_csv(path, low_memory=False)
            else:
                continue
        except Exception as e:
            print(f"  [ERROR] {path}: {e}")
            continue
            
        rows = len(df)
        cols = df.columns.tolist()
        col_lower = {c.lower(): c for c in cols}
        
        # PDB column
        pdb_col = None
        for cand in ['pdb_id', 'pdb', 'pdbid']:
            if cand in col_lower:
                pdb_col = col_lower[cand]
                break
                
        # Chain column
        chain_col = None
        for cand in ['chain_id', 'chain', 'protein_chain']:
            if cand in col_lower:
                chain_col = col_lower[cand]
                break
                
        # WT, POS, MUT
        wt_col = None
        for cand in ['wt_entity', 'wild_type', 'wt']:
            if cand in col_lower: wt_col = col_lower[cand]; break
        pos_col = None
        for cand in ['pos', 'residue_position', 'position']:
            if cand in col_lower: pos_col = col_lower[cand]; break
        mut_col = None
        for cand in ['mut_entity', 'mutant', 'mut']:
            if cand in col_lower: mut_col = col_lower[cand]; break
            
        # Target column
        target_col = None
        for cand in ['normalized_label', 'ddg', 'normalized_ddg', 'normalized_ddg_median', 'experimental_ddg_raw', 'y_true']:
            if cand in col_lower: target_col = col_lower[cand]; break
            
        # Complex column
        complex_col = None
        for cand in ['complex_id', 'complex', 'quaternary_complex_id']:
            if cand in col_lower: complex_col = col_lower[cand]; break
            
        # Source column
        source_col = None
        for cand in ['source_id', 'source', 'dataset_name']:
            if cand in col_lower: source_col = col_lower[cand]; break

        # Parse keys
        keys = []
        pdbs = set()
        complexes = set()
        prot_count = 0
        dna_count = 0
        
        if pdb_col and wt_col and pos_col and mut_col:
            for _, r in df.iterrows():
                p = r[pdb_col]
                ch = r[chain_col] if chain_col else 'A'
                w = r[wt_col]
                po = r[pos_col]
                m = r[mut_col]
                mt = r.get('mutation_type', '')
                if pd.notna(p): pdbs.add(str(p).strip().upper())
                if complex_col and pd.notna(r[complex_col]):
                    complexes.add(str(r[complex_col]).strip())
                elif pd.notna(p):
                    complexes.add(f"COMPLEX_{str(p).strip().upper()}")
                    
                if pd.notna(p) and pd.notna(w) and pd.notna(po) and pd.notna(m):
                    k = normalize_key(p, ch, w, po, m)
                    keys.append(k)
                    if is_dna_mut(w, m, mt):
                        dna_count += 1
                    else:
                        prot_count += 1
        elif pdb_col:
            pdbs = set(df[pdb_col].dropna().astype(str).str.strip().str.upper().unique())
            if complex_col:
                complexes = set(df[complex_col].dropna().astype(str).str.strip().unique())
            else:
                complexes = {f"COMPLEX_{p}" for p in pdbs}
                
        unique_keys = set(keys)
        unique_mutation_keys = len(unique_keys)
        unique_pdbs = len(pdbs)
        unique_cmpx = len(complexes)
        
        # Benchmark overlap
        overlapping_pdbs = pdbs.intersection(bm_pdbs)
        overlapping_keys = unique_keys.intersection(bm_keys)
        pdb_overlap = len(overlapping_pdbs)
        mutation_overlap = len(overlapping_keys)
        
        if pdb_col:
            bm_rows = df[df[pdb_col].astype(str).str.strip().str.upper().isin(bm_pdbs)]
            benchmark_overlap = len(bm_rows)
        else:
            benchmark_overlap = 0
            
        duplicate_count = rows - unique_mutation_keys if unique_mutation_keys > 0 else 0
        repeated_measurement_count = duplicate_count if duplicate_count > 0 else 0
        
        # Sources
        source_ids = ""
        if source_col and source_col in df.columns:
            sources = df[source_col].dropna().astype(str).unique()
            source_ids = ";".join(sorted(sources[:10]))
            assay_source_div = len(sources)
        else:
            source_ids = "derived"
            assay_source_div = 1
            
        exp_target_avail = (target_col is not None) and (df[target_col].notna().sum() > 0)
        struct_avail = pdb_col is not None
        
        # Suitability
        # Dataset is suitable for supervised if target is available and non-bm rows exist
        non_bm_rows = rows - benchmark_overlap
        suitable_supervised = exp_target_avail and (non_bm_rows > 0)
        suitable_unsupervised = struct_avail and not suitable_supervised
        
        record = {
            "path": path.replace('\\', '/'),
            "rows": rows,
            "unique_mutation_keys": unique_mutation_keys,
            "unique_complexes": unique_cmpx,
            "unique_pdbs": unique_pdbs,
            "protein_mutations": prot_count,
            "dna_mutations": dna_count,
            "experimental_target_availability": exp_target_avail,
            "structure_availability": struct_avail,
            "source_ids": source_ids,
            "assay_source_diversity": assay_source_div,
            "benchmark_overlap": benchmark_overlap,
            "pdb_overlap": pdb_overlap,
            "mutation_overlap": mutation_overlap,
            "duplicate_count": duplicate_count,
            "repeated_measurement_count": repeated_measurement_count,
            "suitable_for_supervised": suitable_supervised,
            "suitable_only_unsupervised": suitable_unsupervised
        }
        catalog_records.append(record)
        print(f"  Audited {path}: {rows} rows, {unique_mutation_keys} keys, {unique_pdbs} PDBs, BM overlap: {benchmark_overlap} rows.")

    df_catalog = pd.DataFrame(catalog_records)
    out_csv = "results/stage79/STAGE79_MASTER_DATASET_CATALOG.csv"
    df_catalog.to_csv(out_csv, index=False)
    print(f"\n  Saved Master Dataset Catalog ({len(df_catalog)} datasets) -> {out_csv}")

if __name__ == "__main__":
    main()

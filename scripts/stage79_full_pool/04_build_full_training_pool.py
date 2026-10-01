"""
Stage 79 - Script 04: Build Full Training Pool and Exclusion Log
Assembles the complete non-benchmark mutation universe (~2,146 unique biological mutations,
4,796 observations across 458 complexes and 380 PDBs), enforcing strict complex-level GroupKFold
and logging every scientific exclusion.
Outputs:
  results/stage79/STAGE79_FULL_TRAINING_POOL.csv
  results/stage79/STAGE79_EXCLUSION_LOG.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.stage79_full_pool.canonical_utils import build_canonical_keys, is_dna_mutation

def main():
    print("=== Stage 79 - Step 04: Build Full Training Pool & Exclusion Log ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    # 1. Load Sacred Benchmark Definition
    bm_file = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_file)
    bm_pdbs = set(df_bm['pdb_id'].astype(str).str.strip().str.upper().unique())
    bm_complexes = set(df_bm['complex_id'].astype(str).str.strip().unique())
    print(f"  Benchmark Quarantine: {len(bm_pdbs)} PDBs and {len(bm_complexes)} complexes forbidden.")
    
    exclusion_records = []
    observation_records = []
    
    # 2. Ingest Normalized Observations
    norm_file = "data/unified_2026/mutation_observations_normalized.csv"
    if os.path.exists(norm_file):
        df_norm = pd.read_csv(norm_file, low_memory=False)
        print(f"  Processing Normalized Observations ({len(df_norm)} raw rows)...")
        for idx, r in df_norm.iterrows():
            rec_id = f"norm_{r.get('source_record_id', idx)}"
            p = str(r['pdb_id']).strip().upper() if pd.notna(r['pdb_id']) else ""
            ch = str(r['chain_id']).strip().upper() if pd.notna(r['chain_id']) else "A"
            w = str(r['wt_entity']).strip().upper() if pd.notna(r['wt_entity']) else ""
            po = str(r['pos']).strip() if pd.notna(r['pos']) else ""
            m = str(r['mut_entity']).strip().upper() if pd.notna(r['mut_entity']) else ""
            src = str(r.get('source_id', 'NORM'))
            ddg_val = r.get('normalized_label')
            
            # Exclusion 1: Benchmark PDB contamination
            if p in bm_pdbs:
                exclusion_records.append({
                    "source_file": norm_file,
                    "source_record_id": rec_id,
                    "pdb_id": p,
                    "mutation_key": f"{p}_{ch}_{w}_{po}_{m}",
                    "exclusion_reason": "BENCHMARK_PDB_CONTAMINATION",
                    "scientific_justification": f"PDB {p} belongs to sacred 93-PDB frozen benchmark; full complex isolated."
                })
                continue
                
            # Exclusion 2: Missing target
            if pd.isna(ddg_val):
                exclusion_records.append({
                    "source_file": norm_file,
                    "source_record_id": rec_id,
                    "pdb_id": p,
                    "mutation_key": f"{p}_{ch}_{w}_{po}_{m}",
                    "exclusion_reason": "MISSING_EXPERIMENTAL_TARGET",
                    "scientific_justification": "Normalized experimental ddG label is NaN."
                })
                continue
                
            # Exclusion 3: Invalid entity
            if not p or not w or not po or not m:
                exclusion_records.append({
                    "source_file": norm_file,
                    "source_record_id": rec_id,
                    "pdb_id": p,
                    "mutation_key": f"{p}_{ch}_{w}_{po}_{m}",
                    "exclusion_reason": "INVALID_MUTATION_COORDINATES",
                    "scientific_justification": "Missing PDB, WT, position, or mutant entity."
                })
                continue
                
            keys = build_canonical_keys(p, ch, w, po, m, source_id=src)
            dna_flag = is_dna_mutation(keys['wt_key'], keys['mut_key'], r.get('mutation_type', ''))
            
            observation_records.append({
                "observation_id": f"obs_norm_{idx}",
                "mutation_key": keys['mutation_key'],
                "complex_id": keys['complex_key'],
                "pdb_id": keys['pdb_key'],
                "chain_id": keys['chain_key'],
                "wt_entity": keys['wt_key'],
                "pos": keys['pos_key'],
                "mut_entity": keys['mut_key'],
                "mutation_type": "dna" if dna_flag else "protein",
                "source_id": src,
                "publication_id": str(r.get('pmid', r.get('doi', 'UNKNOWN'))),
                "ddg_raw": float(r.get('raw_label', ddg_val)) if pd.notna(r.get('raw_label')) else float(ddg_val),
                "ddg_normalized": float(ddg_val),
                "source_origin": "unified_normalized_observations"
            })
            
    # 3. Ingest Stage 6 Train Pool (Includes NABE alanine scanning and new independent DNA base-pair mutations)
    s6_file = "data/unified_2026/stage6/stage6_train_pool.parquet"
    if os.path.exists(s6_file):
        df_s6 = pd.read_parquet(s6_file)
        print(f"  Processing Stage 6 Train Pool ({len(df_s6)} raw rows)...")
        for idx, r in df_s6.iterrows():
            rec_id = f"stage6_{r.get('mutation_id', idx)}"
            p = str(r['pdb_id']).strip().upper() if pd.notna(r['pdb_id']) else ""
            ch = str(r['chain_id']).strip().upper() if pd.notna(r['chain_id']) else "A"
            w = str(r['wt_entity']).strip().upper() if pd.notna(r['wt_entity']) else ""
            po = str(r['pos']).strip() if pd.notna(r['pos']) else ""
            m = str(r['mut_entity']).strip().upper() if pd.notna(r['mut_entity']) else ""
            src = str(r.get('source_id', 'STAGE6'))
            cmpx = str(r.get('complex_id', ''))
            ddg_val = r.get('ddg')
            
            if p in bm_pdbs:
                exclusion_records.append({
                    "source_file": s6_file,
                    "source_record_id": rec_id,
                    "pdb_id": p,
                    "mutation_key": f"{p}_{ch}_{w}_{po}_{m}",
                    "exclusion_reason": "BENCHMARK_PDB_CONTAMINATION",
                    "scientific_justification": f"PDB {p} belongs to sacred 93-PDB frozen benchmark."
                })
                continue
                
            if pd.isna(ddg_val):
                exclusion_records.append({
                    "source_file": s6_file,
                    "source_record_id": rec_id,
                    "pdb_id": p,
                    "mutation_key": f"{p}_{ch}_{w}_{po}_{m}",
                    "exclusion_reason": "MISSING_EXPERIMENTAL_TARGET",
                    "scientific_justification": "Stage 6 ddG label is NaN."
                })
                continue
                
            keys = build_canonical_keys(p, ch, w, po, m, complex_id=cmpx, source_id=src)
            dna_flag = is_dna_mutation(keys['wt_key'], keys['mut_key'], r.get('mutation_type', ''))
            
            observation_records.append({
                "observation_id": f"obs_stage6_{idx}",
                "mutation_key": keys['mutation_key'],
                "complex_id": keys['complex_key'],
                "pdb_id": keys['pdb_key'],
                "chain_id": keys['chain_key'],
                "wt_entity": keys['wt_key'],
                "pos": keys['pos_key'],
                "mut_entity": keys['mut_key'],
                "mutation_type": "dna" if dna_flag else "protein",
                "source_id": src,
                "publication_id": str(r.get('publication_id', 'UNKNOWN')),
                "ddg_raw": float(ddg_val),
                "ddg_normalized": float(ddg_val),
                "source_origin": "stage6_train_pool"
            })
            
    # 4. Ingest Quarantined RNA Sets (Documenting Scientific Justification for Exclusion)
    quarantine_files = [
        ("data/unified_2026/quarantine_pempni.csv", "PEMPNI_RNA_QUARANTINE", "Target is RNA-protein complex, not double-stranded DNA."),
        ("data/unified_2026/quarantine_pronab.csv", "PRONAB_RNA_QUARANTINE", "Target is RNA-protein complex, not double-stranded DNA.")
    ]
    for qf, qreason, qjust in quarantine_files:
        if os.path.exists(qf):
            df_q = pd.read_csv(qf, low_memory=False)
            print(f"  Logging Quarantined RNA ({len(df_q)} rows) from {qf}...")
            for idx, r in df_q.iterrows():
                p = str(r.get('pdb_id', '')).strip().upper()
                exclusion_records.append({
                    "source_file": qf,
                    "source_record_id": f"quarantine_{idx}",
                    "pdb_id": p,
                    "mutation_key": str(r.get('mutation_raw', f"Q_{p}_{idx}")),
                    "exclusion_reason": qreason,
                    "scientific_justification": qjust
                })
                
    # Save STAGE79_EXCLUSION_LOG.csv
    df_exc = pd.DataFrame(exclusion_records)
    out_exc = "results/stage79/STAGE79_EXCLUSION_LOG.csv"
    df_exc.to_csv(out_exc, index=False)
    print(f"\n  Saved Exclusion Log: {len(df_exc)} entries logged -> {out_exc}")
    print(f"    Reasons breakdown:\n{df_exc['exclusion_reason'].value_counts()}")
    
    # 5. Build Observations DataFrame and Calculate Replicate Statistics
    df_obs = pd.DataFrame(observation_records)
    print(f"\n  Total Non-Benchmark Observations Retained: {len(df_obs)}")
    print(f"  Unique Biological Mutation Keys: {df_obs['mutation_key'].nunique()}")
    print(f"  Unique Complexes: {df_obs['complex_id'].nunique()}")
    print(f"  Unique PDBs: {df_obs['pdb_id'].nunique()}")
    
    # Compute Replicate / Latent Target Statistics per unique biological mutation
    replicate_stats = df_obs.groupby('mutation_key').agg(
        replicate_count=('ddg_normalized', 'count'),
        latent_ddg_mean=('ddg_normalized', 'mean'),
        latent_ddg_median=('ddg_normalized', 'median'),
        within_mutation_variance=('ddg_normalized', lambda x: float(np.var(x, ddof=1)) if len(x) > 1 else 0.0),
        within_mutation_std=('ddg_normalized', lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
        cross_source_variance=('source_id', lambda x: float(len(set(x))))
    ).reset_index()
    
    df_obs = df_obs.merge(replicate_stats, on='mutation_key', how='left')
    
    # 6. Assign Complex-Disjoint GroupKFold (5 Folds)
    # Strict Invariant: Group = complex_id
    unique_complexes = df_obs[['complex_id']].drop_duplicates().reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)
    unique_complexes['complex_fold'] = 0
    # Group by complex_id itself so each complex is indivisible
    for fold_idx, (_, val_idx) in enumerate(gkf.split(unique_complexes, groups=unique_complexes['complex_id'])):
        unique_complexes.loc[val_idx, 'complex_fold'] = fold_idx + 1
        
    df_obs = df_obs.merge(unique_complexes, on='complex_id', how='left')
    
    # Extreme indicator (|ddG| >= 2.0 kcal/mol)
    df_obs['is_extreme'] = (df_obs['latent_ddg_median'].abs() >= 2.0).astype(int)
    
    # Save STAGE79_FULL_TRAINING_POOL.csv
    out_pool = "results/stage79/STAGE79_FULL_TRAINING_POOL.csv"
    df_obs.to_csv(out_pool, index=False)
    print(f"  Saved Full Training Pool ({len(df_obs)} observation rows, {df_obs['mutation_key'].nunique()} unique mutations) -> {out_pool}")

if __name__ == "__main__":
    main()

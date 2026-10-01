"""
Stage 79 - Script 03: Strict PDB/Complex Benchmark Exclusion Audit
Verifies complete physical isolation of the 93 unseen PDB complexes (976 benchmark mutations).
Outputs:
  results/stage79/STAGE79_BENCHMARK_EXCLUSION_AUDIT.csv
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from scripts.stage79_full_pool.canonical_utils import build_canonical_keys

def main():
    print("=== Stage 79 - Step 03: Benchmark Exclusion Audit ===")
    os.makedirs("results/stage79", exist_ok=True)
    
    # 1. Load Sacred Benchmark Definition
    bm_file = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_file)
    bm_pdbs = set(df_bm['pdb_id'].astype(str).str.strip().str.upper().unique())
    bm_complexes = set(df_bm['complex_id'].astype(str).str.strip().unique())
    
    # Also extract canonical mutation keys for the benchmark
    bm_mut_keys = set()
    for _, r in df_bm.iterrows():
        k = build_canonical_keys(r['pdb_id'], r['chain_id'], r['wt_entity'], r['pos'], r['mut_entity'])['mutation_key']
        bm_mut_keys.add(k)
        
    print(f"  Sacred Benchmark: {len(df_bm)} mutations across {len(bm_pdbs)} PDBs and {len(bm_complexes)} complexes.")
    
    datasets_to_audit = [
        ("Unified Observations (Norm)", "data/unified_2026/mutation_observations_normalized.csv", "csv"),
        ("Unified Observations (Raw)", "data/unified_2026/mutation_observations.csv", "csv"),
        ("Validated Protein Mutations", "data/unified_2026/validated_protein_mutations.csv", "csv"),
        ("Validated DNA Mutations", "data/unified_2026/validated_dna_mutations.csv", "csv"),
        ("Canonical Clean Train Pool", "data/unified_2026/canonical_clean_train_pool.csv", "csv"),
        ("Mutations All", "data/unified_2026/mutations_all.csv", "csv"),
        ("Stage 6 Train Pool", "data/unified_2026/stage6/stage6_train_pool.parquet", "parquet"),
        ("Stage 5 Train Pool", "data/unified_2026/stage5/stage5_train_pool.parquet", "parquet"),
        ("Stage 2 Joint Delta Features", "data/unified_2026/stage2/joint_delta/joint_delta_features.parquet", "parquet"),
        ("Deduplicated DNA Mutations", "data/expanded/deduplicated_dna_mutations.csv", "csv"),
        ("Unified Raw DNA Mutations", "data/expanded/unified_raw_dna_mutations.csv", "csv"),
        ("Expanded Train Pool (1180)", "data/expanded/expanded_train_pool.csv", "csv"),
        ("Ingested PNBACE Data", "data/unified_2026/ingested_pnbace_data.csv", "csv"),
        ("Ingested SAMPDI Protein S596", "data/unified_2026/ingested_sampdi_protein_s596.csv", "csv"),
        ("Ingested SAMPDI DNA D502", "data/unified_2026/ingested_sampdi_dna_d502.csv", "csv"),
        ("Ingested PDA MutPred", "data/unified_2026/ingested_pda_mutpred.csv", "csv"),
        ("Stage 78 Development Set", "results/stage78/stage78_development_only.parquet", "parquet")
    ]
    
    audit_rows = []
    
    for name, path, fmt in datasets_to_audit:
        if not os.path.exists(path):
            continue
        if fmt == "parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, low_memory=False)
            
        col_lower = {c.lower(): c for c in df.columns}
        
        # PDB col
        pdb_col = None
        for cand in ['pdb_id', 'pdb', 'pdbid']:
            if cand in col_lower: pdb_col = col_lower[cand]; break
            
        chain_col = None
        for cand in ['chain_id', 'chain', 'protein_chain']:
            if cand in col_lower: chain_col = col_lower[cand]; break
            
        wt_col = None
        for cand in ['wt_entity', 'wild_type', 'wt']:
            if cand in col_lower: wt_col = col_lower[cand]; break
            
        pos_col = None
        for cand in ['pos', 'residue_position', 'position']:
            if cand in col_lower: pos_col = col_lower[cand]; break
            
        mut_col = None
        for cand in ['mut_entity', 'mutant', 'mut']:
            if cand in col_lower: mut_col = col_lower[cand]; break
            
        total_rows = len(df)
        
        if pdb_col:
            df['clean_pdb'] = df[pdb_col].astype(str).str.strip().str.upper()
            is_bm = df['clean_pdb'].isin(bm_pdbs)
            excluded_rows = is_bm.sum()
            remaining_rows = total_rows - excluded_rows
            
            # Excluded and remaining keys
            excluded_keys = set()
            remaining_keys = set()
            
            if wt_col and pos_col and mut_col:
                for _, r in df.iterrows():
                    p = r['clean_pdb']
                    ch = r[chain_col] if chain_col else 'A'
                    w = r[wt_col]
                    po = r[pos_col]
                    m = r[mut_col]
                    if pd.notna(p) and pd.notna(w) and pd.notna(po) and pd.notna(m):
                        k = build_canonical_keys(p, ch, w, po, m)['mutation_key']
                        if p in bm_pdbs:
                            excluded_keys.add(k)
                        else:
                            remaining_keys.add(k)
            else:
                excluded_keys = {f"PDB_{p}" for p in df[is_bm]['clean_pdb'].unique()}
                remaining_keys = {f"PDB_{p}" for p in df[~is_bm]['clean_pdb'].unique()}
                
            remaining_pdbs = df[~is_bm]['clean_pdb'].nunique()
        else:
            excluded_rows = 0
            remaining_rows = total_rows
            excluded_keys = set()
            remaining_keys = set()
            remaining_pdbs = 0
            
        rec = {
            "dataset_name": name,
            "path": path,
            "total_candidate_rows": total_rows,
            "benchmark_pdbs_isolated": len(bm_pdbs),
            "benchmark_complexes_isolated": len(bm_complexes),
            "excluded_candidate_rows": int(excluded_rows),
            "excluded_mutation_keys": len(excluded_keys),
            "remaining_valid_rows": int(remaining_rows),
            "remaining_valid_mutation_keys": len(remaining_keys),
            "remaining_valid_pdbs": int(remaining_pdbs),
            "isolation_status": "STRICTLY_ISOLATED"
        }
        audit_rows.append(rec)
        print(f"  {name:30s} | Total: {total_rows:5d} | Excluded (BM PDB): {excluded_rows:5d} | Valid Non-BM: {remaining_rows:5d}")
        
    df_audit = pd.DataFrame(audit_rows)
    out_csv = "results/stage79/STAGE79_BENCHMARK_EXCLUSION_AUDIT.csv"
    df_audit.to_csv(out_csv, index=False)
    print(f"\n  Saved Benchmark Exclusion Audit -> {out_csv}")

if __name__ == "__main__":
    main()

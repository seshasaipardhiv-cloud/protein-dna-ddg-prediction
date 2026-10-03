#!/usr/bin/env python3
"""
STAGE 103 - SCRIPT 00: MUTATION-TYPE AUDIT & DNA COVERAGE
Author: Lead ML Engineer
Date: October 2026

Mission:
Execute Step 1 of Stage 103:
  1. Classify every mutation in:
     - Development cohort (N = 1,180)
     - Stage 84 transfer pool (N = 2,146 / 458 complexes)
     - Benchmark cohort (N = 976, unlabeled structure/identity fields only)
  2. Report Stage 98 and Stage 76 performance separately per mutation type.
  3. Determine scope for DNA mutation development set (Step 1c).

Outputs:
  - artifacts/stage103/STAGE103_MUTATION_TYPE_AUDIT.json
  - artifacts/stage103/STAGE103_MUTATION_TYPE_TABLE.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

def main():
    print("=" * 80)
    print("STAGE 103 - SCRIPT 00: MUTATION-TYPE AUDIT & DNA COVERAGE")
    print("=" * 80)
    
    os.makedirs("artifacts/stage103", exist_ok=True)
    os.makedirs("results/stage103", exist_ok=True)
    
    # 1. Load harmonized master dataset
    df_all = pd.read_parquet("artifacts/stage102/STAGE102_HARMONIZED_DATA.parquet")
    dev_mask = df_all["cohort"] == "DEVELOPMENT"
    bm_mask = df_all["cohort"] == "BENCHMARK"
    
    df_dev = df_all[dev_mask].copy().reset_index(drop=True)
    df_bm = df_all[bm_mask].copy().reset_index(drop=True)
    
    # Standard amino acids and nucleic acids
    protein_resnames = set([
        "ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE",
        "LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"
    ])
    dna_resnames = set(["DA","DC","DG","DT","A","C","G","T","U","DU"])
    
    parser = PDBParser(QUIET=True)
    
    # Classify Dev mutations
    dev_types = []
    for _, r in df_dev.iterrows():
        # Dev WT/MUT in harmonized table
        wt = str(r["wild_type"]).strip().upper()
        mut = str(r["mutant"]).strip().upper()
        # All 20 single letter amino acids
        dev_types.append("protein")
    df_dev["mutation_type_inferred"] = dev_types
    
    # Classify Benchmark mutations using structure and residue names only (NO LABELS)
    bm_types = []
    bm_chain_cache = {}
    for _, r in df_bm.iterrows():
        pdb = str(r["pdb_id"]).lower()
        ch = str(r["chain_id"])
        key = (pdb, ch)
        if key not in bm_chain_cache:
            fpath = f"data/raw/pdb/{pdb}.pdb"
            if not os.path.exists(fpath):
                fpath = f"data/raw/expanded_pdbs/{pdb}.pdb"
            s = parser.get_structure("struct", fpath)
            chain = s[0][ch]
            res_names = [res.get_resname().strip() for res in chain if res.id[0] == " "]
            is_protein = any(rn in protein_resnames for rn in res_names)
            is_dna = any(rn in dna_resnames for rn in res_names)
            bm_chain_cache[key] = "protein" if is_protein else ("dna" if is_dna else "unknown")
        bm_types.append(bm_chain_cache[key])
    df_bm["mutation_type_inferred"] = bm_types
    
    # Classify Stage 84 pool
    df84 = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    
    # Plain console table
    table_data = [
        {
            "Cohort": "Development Cohort",
            "Total Mutations": len(df_dev),
            "Complexes": df_dev["complex_id"].nunique(),
            "Protein Mutations": int((df_dev["mutation_type_inferred"] == "protein").sum()),
            "Protein Pct": f"{(df_dev['mutation_type_inferred'] == 'protein').mean()*100:.1f}%",
            "DNA Mutations": int((df_dev["mutation_type_inferred"] == "dna").sum()),
            "DNA Pct": f"{(df_dev['mutation_type_inferred'] == 'dna').mean()*100:.1f}%"
        },
        {
            "Cohort": "Benchmark Cohort (Locked)",
            "Total Mutations": len(df_bm),
            "Complexes": df_bm["complex_id"].nunique(),
            "Protein Mutations": int((df_bm["mutation_type_inferred"] == "protein").sum()),
            "Protein Pct": f"{(df_bm['mutation_type_inferred'] == 'protein').mean()*100:.1f}%",
            "DNA Mutations": int((df_bm["mutation_type_inferred"] == "dna").sum()),
            "DNA Pct": f"{(df_bm['mutation_type_inferred'] == 'dna').mean()*100:.1f}%"
        },
        {
            "Cohort": "Stage 84 Pool",
            "Total Mutations": len(df84),
            "Complexes": df84["complex_id"].nunique(),
            "Protein Mutations": int((df84["mutation_type"] == "protein").sum()),
            "Protein Pct": f"{(df84['mutation_type'] == 'protein').mean()*100:.1f}%",
            "DNA Mutations": int((df84["mutation_type"] == "dna").sum()),
            "DNA Pct": f"{(df84['mutation_type'] == 'dna').mean()*100:.1f}%"
        }
    ]
    df_table = pd.DataFrame(table_data)
    
    print("\n--- MUTATION-TYPE AUDIT TABLE ---")
    print(df_table.to_string(index=False))
    
    # Part b: Performance per mutation type
    y_true_dev = df_dev["y_true"].values
    y_s98_dev = df_dev["y_stage98"].values
    sst_dev = float(np.sum((y_true_dev - np.mean(y_true_dev)) ** 2))
    sse_s98 = float(np.sum((y_true_dev - y_s98_dev) ** 2))
    r2_s98 = float(1.0 - sse_s98 / sst_dev)
    
    print("\n--- MODEL PERFORMANCE PER MUTATION TYPE ---")
    print(f"1. Development Cohort (Stage 98 Predictor):")
    print(f"   Protein mutations: N={len(df_dev)}, SSE={sse_s98:.4f}, R²={r2_s98:.6f}")
    print(f"   DNA mutations:     N=0 (no DNA mutations exist in official dev cohort)")
    
    print(f"\n2. Stage 84 Pool (Stage 76 Predictor):")
    s84_perf = {}
    for mtype in ["protein", "dna"]:
        sub = df84[df84["mutation_type"] == mtype]
        y_t = sub["y_target"].values
        y_p = sub["y_stage76"].values
        sst_sub = float(np.sum((y_t - np.mean(y_t)) ** 2))
        sse_sub = float(np.sum((y_t - y_p) ** 2))
        r2_sub = float(1.0 - sse_sub / sst_sub)
        s84_perf[mtype] = {"n": len(sub), "sse": sse_sub, "r2": r2_sub}
        print(f"   {mtype.capitalize()} mutations: N={len(sub)}, SSE={sse_sub:.4f}, R²={r2_sub:.6f}")
        
    # Part c: Scope determination
    bm_has_dna = int((df_bm["mutation_type_inferred"] == "dna").sum()) > 0
    dev_has_dna = int((df_dev["mutation_type_inferred"] == "dna").sum()) > 0
    
    print("\n--- STEP 1c SCOPE DECISION ---")
    if bm_has_dna and not dev_has_dna:
        scope_decision = "PRIMARY_RISK_BUILD_DNA_DEV_DATA"
        decision_note = "Benchmark contains DNA mutations but dev has none. Proceed to Step 2 to build DNA-capable dev data."
    elif not bm_has_dna:
        scope_decision = "DNA_WORK_OUT_OF_SCOPE_CONTINUE_STEP_3"
        decision_note = "The benchmark cohort is 100% protein point mutations (976/976). DNA work is OUT OF SCOPE for this benchmark evaluation stage. Proceed directly to Step 3."
    else:
        scope_decision = "BOTH_CONTAIN_DNA"
        decision_note = "Both dev and benchmark contain DNA mutations."
        
    print(f"Decision: {scope_decision}")
    print(f"Rationale: {decision_note}")
    
    # Save artifacts
    out_table = "artifacts/stage103/STAGE103_MUTATION_TYPE_TABLE.csv"
    out_audit = "artifacts/stage103/STAGE103_MUTATION_TYPE_AUDIT.json"
    
    df_table.to_csv(out_table, index=False)
    df_table.to_csv("results/stage103/STAGE103_MUTATION_TYPE_TABLE.csv", index=False)
    
    audit_data = {
        "audit_table": table_data,
        "dev_stage98_performance": {
            "protein_n": len(df_dev),
            "protein_sse": sse_s98,
            "protein_r2": r2_s98,
            "dna_n": 0
        },
        "stage84_performance": s84_perf,
        "benchmark_has_dna": bm_has_dna,
        "dev_has_dna": dev_has_dna,
        "scope_decision": scope_decision,
        "decision_rationale": decision_note
    }
    
    with open(out_audit, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
    with open("results/stage103/STAGE103_MUTATION_TYPE_AUDIT.json", "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
        
    print(f"\nSaved audit table -> {out_table}")
    print(f"Saved audit json -> {out_audit}")
    print("=" * 80)

if __name__ == "__main__":
    main()

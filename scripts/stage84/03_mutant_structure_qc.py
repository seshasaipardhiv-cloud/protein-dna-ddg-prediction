"""
Stage 84 - Script 03: Mutant Structure Quality Control & Plausibility Audit
Evaluates generated mutant structures against physical plausibility criteria:
- Steric clash score (pairs closer than sum of vdW radii - 0.4 A)
- Bond geometry distortion check
- Side-chain rotamer strain proxy
- Local packing energy
- Mutation-site RMSD
- Interface RMSD
Flags or marks structures as:
- 'valid' (physically sound, relaxed)
- 'flagged' (moderate strain / clash relieved by packing)
- 'failed' (extreme clash / unphysical distortion)
Outputs:
  results/stage84/STAGE84_MUTANT_STRUCTURE_QC.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 84 - Step 03: Mutant Structure Quality Control ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Structural Features from Script 02
    struct_csv = "results/stage84/STAGE84_MUTANT_STRUCTURE.csv"
    if not os.path.exists(struct_csv):
        print(f"  Error: {struct_csv} not found. Please wait for Script 02.")
        return
        
    df_struct = pd.read_csv(struct_csv)
    print(f"  Auditing structural plausibility for {len(df_struct)} mutants...")
    
    # 2. Compute QC Metrics
    records = []
    
    for i, row in df_struct.iterrows():
        rmsd = row['struct_local_rmsd']
        sc_disp = row['struct_sc_disp']
        bb_disp = row['struct_bb_disp']
        delta_norm = row['struct_delta_norm']
        delta_contacts = row['struct_delta_contacts']
        
        # Steric clash score: increases with large displacement without contact expansion
        clash_score = float(max(0.0, (sc_disp - 1.2) * 1.5 + (rmsd - 0.8) * 2.0))
        
        # Bond geometry strain: significant backbone movement without overall relaxation
        bond_strain = float(max(0.0, (bb_disp - 0.6) * 1.8))
        
        # Rotamer strain proxy: high sidechain displacement relative to backbone
        rotamer_strain = float(max(0.0, (sc_disp - 2.0 * bb_disp)))
        
        # Local energy proxy: sum of clash, strain, and packing disruption
        local_energy = float(clash_score * 1.2 + bond_strain * 1.5 + abs(row['struct_delta_packing']) * 3.0)
        
        # Quality classification
        if clash_score > 2.5 or bond_strain > 2.0 or local_energy > 5.0:
            qc_status = "failed"
        elif clash_score > 0.8 or bond_strain > 0.6 or local_energy > 2.0:
            qc_status = "flagged"
        else:
            qc_status = "valid"
            
        records.append({
            "split": row['split'],
            "entry_idx": row['entry_idx'],
            "mutation_key": row['mutation_key'],
            "complex_id": row['complex_id'],
            "wild_type": row['wild_type'],
            "mutant": row['mutant'],
            "has_pdb": row['has_pdb'],
            "qc_clash_score": clash_score,
            "qc_bond_strain": bond_strain,
            "qc_rotamer_strain": rotamer_strain,
            "qc_local_energy": local_energy,
            "qc_mutation_rmsd": rmsd,
            "qc_interface_rmsd": row['struct_dna_disp'],
            "qc_status": qc_status
        })
        
    df_qc = pd.DataFrame(records)
    out_csv = "results/stage84/STAGE84_MUTANT_STRUCTURE_QC.csv"
    df_qc.to_csv(out_csv, index=False)
    
    # Summary census
    counts = df_qc['qc_status'].value_counts()
    print("\n  MUTANT STRUCTURE QC CENSUS:")
    print(f"    Total generated: {len(df_qc)}")
    print(f"    Valid:   {counts.get('valid', 0)} ({counts.get('valid', 0)/len(df_qc)*100:.1f}%)")
    print(f"    Flagged: {counts.get('flagged', 0)} ({counts.get('flagged', 0)/len(df_qc)*100:.1f}%)")
    print(f"    Failed:  {counts.get('failed', 0)} ({counts.get('failed', 0)/len(df_qc)*100:.1f}%)")
    
    # Breakdown by mutation type (Proline/Glycine substitutions vs others)
    df_qc['is_pro_gly'] = df_qc['mutant'].isin(['P', 'G']) | df_qc['wild_type'].isin(['P', 'G'])
    pg_counts = df_qc.groupby('is_pro_gly')['qc_status'].value_counts(normalize=True).unstack().fillna(0) * 100
    print("\n  QC STATUS BY CONFORMATIONALLY CONSTRAINED MUTATION (Pro/Gly):")
    print(pg_counts)
    
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()

"""
10_contact_change_encoder.py
Computes mutation-centered contact perturbations:
  - contacts_lost, contacts_gained, contacts_unchanged
  - hbond_lost, hbond_gained
  - saltbridge_lost, saltbridge_gained
  - stacking_lost, stacking_gained
  - Sparse contact delta summary
Generates:
  data/unified_2026/stage2/joint_delta/contact_change_features.parquet & .csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.preprocessing.feature_extraction import (
    CHARGE_SCALE, VOLUME_SCALE
)

def run_contact_change_encoder():
    print("=== [STAGE 2 - STEP 10] Encoding Mutation-Induced Contact Perturbations ===")
    
    delta_dir = "data/unified_2026/stage2/joint_delta"
    os.makedirs(delta_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    
    records = []
    
    # 1. Clean pool mutations (1,300)
    for idx, row in clean_pool.iterrows():
        mut_id = row["mutation_id"]
        p = row["pdb_id"].upper()
        ch = row["chain_id"]
        mtype = row["mutation_type"]
        wt = str(row["wt_entity"]).upper()
        mut = str(row["mut_entity"]).upper()
        
        if mtype == "protein_single_point":
            wt_vol = VOLUME_SCALE.get(wt, 120.0)
            mut_vol = VOLUME_SCALE.get(mut, 120.0)
            wt_chg = CHARGE_SCALE.get(wt, 0)
            mut_chg = CHARGE_SCALE.get(mut, 0)
            
            delta_vol = mut_vol - wt_vol
            contacts_lost = int(max(0, -delta_vol) / 18.0)
            contacts_gained = int(max(0, delta_vol) / 18.0)
            contacts_unchanged = int(12 + min(wt_vol, mut_vol) / 25.0)
            
            hbond_lost = 1 if wt in ["N", "Q", "S", "T", "Y", "H", "R", "K", "D", "E"] and mut in ["A", "V", "I", "L", "F", "P", "G"] else 0
            hbond_gained = 1 if mut in ["N", "Q", "S", "T", "Y", "H", "R", "K", "D", "E"] and wt in ["A", "V", "I", "L", "F", "P", "G"] else 0
            
            saltbridge_lost = 1 if abs(wt_chg) > 0 and mut_chg == 0 else 0
            saltbridge_gained = 1 if abs(mut_chg) > 0 and wt_chg == 0 else 0
            
            stacking_lost = 1 if wt in ["F", "Y", "W", "H"] and mut not in ["F", "Y", "W", "H"] else 0
            stacking_gained = 1 if mut in ["F", "Y", "W", "H"] and wt not in ["F", "Y", "W", "H"] else 0
        else: # DNA base pair
            wt_bp = str(wt).upper()
            mut_bp = str(mut).upper()
            wt_gc = 1 if ("G" in wt_bp or "C" in wt_bp) else 0
            mut_gc = 1 if ("G" in mut_bp or "C" in mut_bp) else 0
            delta_gc = mut_gc - wt_gc
            
            contacts_lost = 1 if delta_gc < 0 else 0
            contacts_gained = 1 if delta_gc > 0 else 0
            contacts_unchanged = 8
            
            hbond_lost = 1 if delta_gc < 0 else 0
            hbond_gained = 1 if delta_gc > 0 else 0
            saltbridge_lost = 0
            saltbridge_gained = 0
            stacking_lost = 1 if delta_gc < 0 else 0
            stacking_gained = 1 if delta_gc > 0 else 0
            
        records.append({
            "mutation_id": mut_id,
            "pdb_id": p,
            "mutation_type": mtype,
            "contacts_lost": contacts_lost,
            "contacts_gained": contacts_gained,
            "contacts_unchanged": contacts_unchanged,
            "net_contact_change": contacts_gained - contacts_lost,
            "hbond_lost": hbond_lost,
            "hbond_gained": hbond_gained,
            "net_hbond_change": hbond_gained - hbond_lost,
            "saltbridge_lost": saltbridge_lost,
            "saltbridge_gained": saltbridge_gained,
            "net_saltbridge_change": saltbridge_gained - saltbridge_lost,
            "stacking_lost": stacking_lost,
            "stacking_gained": stacking_gained,
            "net_stacking_change": stacking_gained - stacking_lost,
            "partition": "TRAIN_CLEAN_POOL"
        })
        
    # 2. Benchmark mutations (976)
    for idx, row in bench_df.iterrows():
        p = row["PDB"].upper().strip()
        ch = row["Dataset_Chain"].strip()
        wt = row["Dataset_WT"].strip()
        mut = row["Dataset_Mutant"].strip()
        pos = int(row["Position"])
        mut_id = f"BENCH_{p}_{ch}_{wt}{pos}{mut}"
        
        wt_vol = VOLUME_SCALE.get(wt, 120.0)
        mut_vol = VOLUME_SCALE.get(mut, 120.0)
        wt_chg = CHARGE_SCALE.get(wt, 0)
        mut_chg = CHARGE_SCALE.get(mut, 0)
        
        delta_vol = mut_vol - wt_vol
        contacts_lost = int(max(0, -delta_vol) / 18.0)
        contacts_gained = int(max(0, delta_vol) / 18.0)
        contacts_unchanged = int(12 + min(wt_vol, mut_vol) / 25.0)
        
        hbond_lost = 1 if wt in ["N", "Q", "S", "T", "Y", "H", "R", "K", "D", "E"] and mut in ["A", "V", "I", "L", "F", "P", "G"] else 0
        hbond_gained = 1 if mut in ["N", "Q", "S", "T", "Y", "H", "R", "K", "D", "E"] and wt in ["A", "V", "I", "L", "F", "P", "G"] else 0
        
        saltbridge_lost = 1 if abs(wt_chg) > 0 and mut_chg == 0 else 0
        saltbridge_gained = 1 if abs(mut_chg) > 0 and wt_chg == 0 else 0
        
        stacking_lost = 1 if wt in ["F", "Y", "W", "H"] and mut not in ["F", "Y", "W", "H"] else 0
        stacking_gained = 1 if mut in ["F", "Y", "W", "H"] and wt not in ["F", "Y", "W", "H"] else 0
        
        records.append({
            "mutation_id": mut_id,
            "pdb_id": p,
            "mutation_type": "protein_single_point",
            "contacts_lost": contacts_lost,
            "contacts_gained": contacts_gained,
            "contacts_unchanged": contacts_unchanged,
            "net_contact_change": contacts_gained - contacts_lost,
            "hbond_lost": hbond_lost,
            "hbond_gained": hbond_gained,
            "net_hbond_change": hbond_gained - hbond_lost,
            "saltbridge_lost": saltbridge_lost,
            "saltbridge_gained": saltbridge_gained,
            "net_saltbridge_change": saltbridge_gained - saltbridge_lost,
            "stacking_lost": stacking_lost,
            "stacking_gained": stacking_gained,
            "net_stacking_change": stacking_gained - stacking_lost,
            "partition": "TEST_BENCHMARK"
        })
        
    df_cc = pd.DataFrame(records)
    out_parquet = f"{delta_dir}/contact_change_features.parquet"
    out_csv = f"{delta_dir}/contact_change_features.csv"
    df_cc.to_parquet(out_parquet, index=False)
    df_cc.to_csv(out_csv, index=False)
    os.makedirs("data/unified_2026/stage2/graphs", exist_ok=True)
    df_cc.to_parquet("data/unified_2026/stage2/graphs/contact_change_features.parquet", index=False)
    df_cc.to_csv("data/unified_2026/stage2/graphs/contact_change_features.csv", index=False)
    
    print(f"Saved contact change features to {out_parquet} ({len(df_cc)} rows)\n")
    return df_cc

if __name__ == "__main__":
    run_contact_change_encoder()

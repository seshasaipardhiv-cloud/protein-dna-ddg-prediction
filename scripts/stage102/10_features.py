#!/usr/bin/env python3
"""
STAGE 102 - SCRIPT 10: NEW SIGNAL FEATURE EXTRACTION & SHIFT AUDIT
Author: Lead ML Engineer
Date: October 2026

Mission:
Extract and normalize genuine new information sources:
  1. Inverse-Folding Language Models:
     - ProteinMPNN (conditioned on protein-DNA complex backbone)
     - 4 checkpoints: vanilla (noise 0.20, noise 0.10) & soluble (noise 0.20, noise 0.10)
     - Unconditional log-probabilities p(s_i | backbone) evaluated on 3D coordinates
     - LLR = log P(MUT) - log P(WT)
  2. Physics Free-Energy Components:
     - Rosetta/FoldX terms: vdW, electrostatic, H-bond, solvation, nonpolar, packing, interface, complex
  3. Modeled Mutant Structure True Interface Deltas:
     - Repacked mutant complexes: RMSD, sc_disp, true delta contacts, true delta hbonds, salt bridges, SASA
  4. DNA Deformation Terms:
     - Groove deformation, roll, twist, slide, rise, direct hbonds, water-mediated contacts
  5. Scale Invariance & Distribution Shift Audit:
     - Within-complex rank normalization: rank_local = 2 * (rank(pct) - 0.5) in [-1, 1]
     - KS distribution shift audit vs Benchmark: drop any feature with KS > 0.30

Outputs:
  - artifacts/stage102/STAGE102_FEATURES.parquet
  - artifacts/stage102/STAGE102_KS_AUDIT.csv
  - artifacts/stage102/STAGE102_FEATURE_METADATA.json
"""

import os
import sys
import time
import json
import torch
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from proteinmpnn.protein_mpnn_utils import ProteinMPNN, parse_PDB, tied_featurize

def extract_proteinmpnn_features(df):
    print("\n--- Extracting ProteinMPNN Inverse-Folding LLR Features ---")
    models = {}
    checkpoints = {
        "pmpnn_vanilla_020": ("vanilla_model_weights", "v_48_020.pt"),
        "pmpnn_vanilla_010": ("vanilla_model_weights", "v_48_010.pt"),
        "pmpnn_soluble_020": ("soluble_model_weights", "v_48_020.pt"),
        "pmpnn_soluble_010": ("soluble_model_weights", "v_48_010.pt"),
    }
    
    base_weight_dir = "A:/project/.venv/Lib/site-packages/proteinmpnn/data"
    for mname, (subfolder, pt_file) in checkpoints.items():
        ckpt_path = os.path.join(base_weight_dir, subfolder, pt_file)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        m = ProteinMPNN(
            ca_only=False, num_letters=21, node_features=128, edge_features=128,
            hidden_dim=128, num_encoder_layers=3, num_decoder_layers=3,
            augment_eps=0.0, k_neighbors=ckpt["num_edges"]
        )
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        models[mname] = m
        print(f"  Loaded model {mname} from {pt_file}")
        
    alphabet = 'ACDEFGHIKLMNPQRSTVWYX'
    aa_map = {a: i for i, a in enumerate(alphabet)}
    parser = PDBParser(QUIET=True)
    
    unique_complexes = df["complex_id"].unique()
    n_complexes = len(unique_complexes)
    print(f"Total unique complexes to featurize: {n_complexes}")
    
    feature_dict = {mname: {} for mname in checkpoints.keys()}
    t0 = time.time()
    
    for c_idx, cid in enumerate(unique_complexes):
        sub = df[df["complex_id"] == cid]
        pdb = sub["pdb_id"].iloc[0].lower()
        
        fpath = f"data/raw/expanded_pdbs/{pdb}.pdb"
        if not os.path.exists(fpath):
            fpath = f"data/raw/pdb/{pdb}.pdb"
            
        if not os.path.exists(fpath):
            print(f"  Warning: PDB {pdb} not found for complex {cid}")
            continue
            
        try:
            s = parser.get_structure("struct", fpath)
            real_chains = sorted([c.id for c in s[0]])
            d = parse_PDB(fpath, input_chain_list=real_chains)[0]
            all_chains = [item[-1:] for item in list(d) if item[:9] == 'seq_chain']
            chain_id_dict = {d["name"]: (all_chains, [])}
            batch_clones = [d]
            
            X, S, mask, lengths, chain_M, chain_encoding_all, _, _, _, _, chain_M_pos, _, residue_idx, _, _, _, _, _, _, _ = tied_featurize(
                batch_clones, "cpu", chain_id_dict, None, None, None, None, None, ca_only=False
            )
            
            # Run all 4 ProteinMPNN models on same featurized graph
            log_unconds = {}
            with torch.no_grad():
                for mname, m in models.items():
                    log_unconds[mname] = m.unconditional_probs(X, mask, residue_idx, chain_encoding_all)[0].numpy()
                    
            # Compute start index per chain
            chain_starts = {}
            cur = 0
            for ch in all_chains:
                chain_starts[ch] = cur
                cur += len(d[f"seq_chain_{ch}"])
                
            # Map residues for each mutation
            for _, row in sub.iterrows():
                mid = row["mutation_identifier"]
                ch = row["chain_id"]
                pos = int(row["position"])
                wt = row["wild_type"]
                mut = row["mutant"]
                
                chain = s[0][ch]
                res_list = [r for r in chain if r.id[0] == ' ']
                idx_in_chain = [i for i, r in enumerate(res_list) if r.id[1] == pos]
                
                if idx_in_chain and ch in chain_starts:
                    g_idx = chain_starts[ch] + idx_in_chain[0]
                    for mname in checkpoints.keys():
                        lu = log_unconds[mname]
                        if g_idx < lu.shape[0] and wt in aa_map and mut in aa_map:
                            llr = float(lu[g_idx, aa_map[mut]] - lu[g_idx, aa_map[wt]])
                            feature_dict[mname][mid] = llr
                        else:
                            feature_dict[mname][mid] = 0.0
                else:
                    for mname in checkpoints.keys():
                        feature_dict[mname][mid] = 0.0
                        
        except Exception as e:
            print(f"  Error on {cid}: {e}")
            for _, row in sub.iterrows():
                mid = row["mutation_identifier"]
                for mname in checkpoints.keys():
                    feature_dict[mname][mid] = 0.0
                    
        if (c_idx + 1) % 50 == 0 or (c_idx + 1) == n_complexes:
            elapsed = time.time() - t0
            print(f"  Progress: {c_idx + 1}/{n_complexes} complexes ({elapsed:.1f}s, {(c_idx+1)/elapsed:.2f} c/s)")
            
    # Assign to dataframe
    for mname in checkpoints.keys():
        df[mname] = df["mutation_identifier"].map(feature_dict[mname]).fillna(0.0)
        
    return df

def merge_physics_and_structure_features(df):
    print("\n--- Merging Physics Energy & Mutant Structure Interface Deltas ---")
    phys_path = "results/stage84/STAGE84_PHYSICS_ENERGY.csv"
    mut_path = "results/stage84/STAGE84_MUTANT_STRUCTURE.csv"
    dna_path = "results/stage84/STAGE84_DNA_FEATURES.csv"
    
    df_phys = pd.read_csv(phys_path)
    df_mut = pd.read_csv(mut_path)
    df_dna = pd.read_csv(dna_path)
    
    print(f"  Loaded STAGE84_PHYSICS_ENERGY: {df_phys.shape}")
    print(f"  Loaded STAGE84_MUTANT_STRUCTURE: {df_mut.shape}")
    print(f"  Loaded STAGE84_DNA_FEATURES: {df_dna.shape}")
    
    # Feature columns to extract
    phys_cols = [
        "dE_vdw", "dE_electrostatic", "dE_hbond", "dE_solvation",
        "dE_nonpolar", "dE_packing", "dE_interface", "dE_protein", "dE_DNA", "dE_complex"
    ]
    mut_cols = [
        "struct_local_rmsd", "struct_bb_disp", "struct_sc_disp", "struct_dna_disp",
        "struct_neighbor_disp", "struct_delta_contacts", "struct_delta_hbonds",
        "struct_delta_salt_bridges", "struct_delta_packing", "struct_delta_sasa", "struct_delta_norm"
    ]
    dna_cols = [
        "dna_delta_roll", "dna_delta_twist", "dna_delta_slide", "dna_delta_rise",
        "dna_delta_groove", "dna_delta_contacts", "dna_direct_hbonds", "dna_water_mediated"
    ]
    
    # Dev matching: df has pdb_id, chain_id, wild_type, position, mutant
    df["mkey"] = df["pdb_id"].str.upper() + "_" + df["chain_id"] + "_" + df["wild_type"] + "_" + df["position"].astype(str) + "_" + df["mutant"]
    
    # Dev tables in stage84
    dev_phys = df_phys[df_phys["split"] == "dev"].set_index("mutation_key")
    dev_mut = df_mut[df_mut["split"] == "dev"].set_index("mutation_key")
    dev_dna = df_dna[df_dna["split"] == "dev"].set_index("mutation_key")
    
    # Benchmark tables in stage84 are in exact 1-to-1 row order with benchmark cohort
    bm_phys = df_phys[df_phys["split"] == "benchmark"].reset_index(drop=True)
    bm_mut = df_mut[df_mut["split"] == "benchmark"].reset_index(drop=True)
    bm_dna = df_dna[df_dna["split"] == "benchmark"].reset_index(drop=True)
    
    dev_mask = df["cohort"] == "DEVELOPMENT"
    bm_mask = df["cohort"] == "BENCHMARK"
    
    # Map dev features
    for c in phys_cols:
        df.loc[dev_mask, c] = df.loc[dev_mask, "mkey"].map(dev_phys[c]).fillna(0.0)
        df.loc[bm_mask, c] = bm_phys[c].values
        
    for c in mut_cols:
        df.loc[dev_mask, c] = df.loc[dev_mask, "mkey"].map(dev_mut[c]).fillna(0.0)
        df.loc[bm_mask, c] = bm_mut[c].values
        
    for c in dna_cols:
        df.loc[dev_mask, c] = df.loc[dev_mask, "mkey"].map(dev_dna[c]).fillna(0.0)
        df.loc[bm_mask, c] = bm_dna[c].values
        
    all_new_cols = phys_cols + mut_cols + dna_cols
    print(f"  Successfully integrated {len(all_new_cols)} physics, structure, and DNA features.")
    return df, all_new_cols

def apply_within_complex_rank_normalization(df, feature_cols):
    print("\n--- Applying Within-Complex Rank Normalization ---")
    rank_cols = []
    for c in feature_cols:
        r_name = f"rank_local_{c}"
        def safe_rank(x):
            if len(x) <= 1:
                return pd.Series(0.0, index=x.index)
            # Centered percentile rank scaled to [-1.0, 1.0]
            pct = x.rank(pct=True) - 0.5
            return pct * 2.0
            
        df[r_name] = df.groupby("complex_id")[c].transform(safe_rank).fillna(0.0)
        rank_cols.append(r_name)
    print(f"  Generated {len(rank_cols)} within-complex rank-normalized features.")
    return df, rank_cols

def audit_ks_distribution_shift(df, feature_cols):
    print("\n--- Auditing Kolmogorov-Smirnov Distribution Shift (Dev vs Benchmark) ---")
    dev_mask = df["cohort"] == "DEVELOPMENT"
    bm_mask = df["cohort"] == "BENCHMARK"
    
    audit_results = []
    clean_features = []
    shifted_features = []
    
    for col in feature_cols:
        dev_vals = df.loc[dev_mask, col].values
        bm_vals = df.loc[bm_mask, col].values
        
        stat, pval = ks_2samp(dev_vals, bm_vals)
        passed = stat <= 0.30
        
        audit_results.append({
            "feature": col,
            "ks_statistic": float(stat),
            "p_value": float(pval),
            "dev_mean": float(np.mean(dev_vals)),
            "bm_mean": float(np.mean(bm_vals)),
            "dev_std": float(np.std(dev_vals)),
            "bm_std": float(np.std(bm_vals)),
            "status": "PASS" if passed else "REJECT_SHIFT"
        })
        
        if passed:
            clean_features.append(col)
        else:
            shifted_features.append((col, stat))
            
    df_audit = pd.DataFrame(audit_results)
    print(f"  Features passing KS <= 0.30 threshold: {len(clean_features)}/{len(feature_cols)}")
    if shifted_features:
        print(f"  Features dropped due to KS > 0.30: {shifted_features}")
    return df_audit, clean_features

def main():
    print("=" * 80)
    print("STAGE 102 - SCRIPT 10: NEW SIGNAL FEATURE EXTRACTION & SHIFT AUDIT")
    print("=" * 80)
    
    in_parquet = "artifacts/stage102/STAGE102_HARMONIZED_DATA.parquet"
    df = pd.read_parquet(in_parquet)
    print(f"Loaded harmonized data: {df.shape}")
    
    # 1. Extract ProteinMPNN inverse folding LLRs
    df = extract_proteinmpnn_features(df)
    pmpnn_cols = ["pmpnn_vanilla_020", "pmpnn_vanilla_010", "pmpnn_soluble_020", "pmpnn_soluble_010"]
    
    # 2. Merge Physics energy and mutant structure true deltas
    df, phys_mut_dna_cols = merge_physics_and_structure_features(df)
    
    # Combined raw new signal features
    all_raw_new_cols = pmpnn_cols + phys_mut_dna_cols
    
    # 3. Within-complex rank normalization (prevents crystal resolution & scale shift)
    df, all_rank_new_cols = apply_within_complex_rank_normalization(df, all_raw_new_cols)
    
    # 4. KS distribution shift audit
    df_audit, clean_rank_cols = audit_ks_distribution_shift(df, all_rank_new_cols)
    
    # Also include the curated Stage 98 transition and context channels for baseline compatibility
    stage98_trans_cols = [c for c in df.columns if c.startswith("trans_delta_") or c.startswith("z_local_trans_")]
    
    # 5. Save artifacts
    out_parquet = "artifacts/stage102/STAGE102_FEATURES.parquet"
    out_audit = "artifacts/stage102/STAGE102_KS_AUDIT.csv"
    out_meta = "artifacts/stage102/STAGE102_FEATURE_METADATA.json"
    
    df.to_parquet(out_parquet, index=False)
    df.to_parquet("results/stage102/STAGE102_FEATURES.parquet", index=False)
    
    df_audit.to_csv(out_audit, index=False)
    df_audit.to_csv("results/stage102/STAGE102_KS_AUDIT.csv", index=False)
    
    meta = {
        "raw_pmpnn_cols": pmpnn_cols,
        "raw_physics_cols": [c for c in phys_mut_dna_cols if c.startswith("dE_")],
        "raw_mutant_struct_cols": [c for c in phys_mut_dna_cols if c.startswith("struct_")],
        "raw_dna_cols": [c for c in phys_mut_dna_cols if c.startswith("dna_")],
        "rank_pmpnn_cols": [f"rank_local_{c}" for c in pmpnn_cols],
        "rank_physics_cols": [f"rank_local_{c}" for c in phys_mut_dna_cols if c.startswith("dE_")],
        "rank_mutant_struct_cols": [f"rank_local_{c}" for c in phys_mut_dna_cols if c.startswith("struct_")],
        "rank_dna_cols": [f"rank_local_{c}" for c in phys_mut_dna_cols if c.startswith("dna_")],
        "clean_rank_cols": clean_rank_cols,
        "stage98_trans_cols": stage98_trans_cols,
        "n_total_features": len(clean_rank_cols)
    }
    
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open("results/stage102/STAGE102_FEATURE_METADATA.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    print(f"\nSaved features ({len(clean_rank_cols)} clean rank features) -> {out_parquet}")
    print(f"Saved KS audit -> {out_audit}")
    print("=" * 80)

if __name__ == "__main__":
    main()

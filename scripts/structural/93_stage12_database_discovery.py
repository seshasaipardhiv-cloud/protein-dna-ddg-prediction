"""
93_stage12_database_discovery.py
Stage 12 Candidate Discovery & Master Inventory Construction

Systematically discovers and catalogs every possible protein-DNA mutation candidate across:
- Primary structural databases (RCSB / wwPDB metadata, structure_registry, structure_inventory)
- Protein-nucleic-acid mutation resources (ProNAB, SAMPDI, PnBACE, PEMPNI, PDA-MutPred)
- Curated literature sources (PubMed IDs, DOIs)

Outputs:
- data/structural/stage12_raw_candidate_mutations.parquet
- reports/stage12_candidate_inventory.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    print("=" * 70)
    print("STAGE 12 - SCRIPT 93: RAW CANDIDATE MUTATION INVENTORY")
    print("=" * 70)

    # 1. Load Registry & Resolution Map
    reg_path = Path("data/unified_2026/structure_registry.csv")
    if reg_path.exists():
        reg = pd.read_csv(reg_path).set_index("pdb_id")
        res_map = reg["resolution_angstrom"].to_dict()
        method_map = reg["experimental_method"].to_dict()
        date_map = reg["deposition_date"].to_dict()
    else:
        res_map, method_map, date_map = {}, {}, {}

    candidates = []

    # -------------------------------------------------------------
    # Source A: Structure Inventory Tier A (Experimental WT/MUT Pairs)
    # -------------------------------------------------------------
    inv_path = Path("data/structural/structure_inventory.csv")
    if inv_path.exists():
        inv = pd.read_csv(inv_path)
        tier_a = inv[inv["experimental_flag"] == True].copy()
        print(f"Loading {len(tier_a)} Tier A experimental pairs from structure_inventory...")
        
        for idx, row in tier_a.iterrows():
            wt_pdb = str(row["wt_pdb"]).upper()
            mut_pdb = str(row["mut_pdb"]).upper()
            pos = int(row["pos"]) if pd.notna(row["pos"]) else np.nan
            wt_aa = str(row["wt_aa"]).upper()
            mut_aa = str(row["mut_aa"]).upper()
            wt_chain = str(row["wt_chain"])
            mut_chain = str(row["mut_chain"])
            mut_str = f"{wt_aa}{pos}{mut_aa}" if pd.notna(pos) else ""
            bio_key = f"{wt_pdb}_{wt_chain}_{pos}_{wt_aa}_{mut_aa}"
            cand_id = f"CAND_EXPA_{idx:04d}"

            candidates.append({
                "candidate_id": cand_id,
                "source_database": "PDB_Experimental_Inventory",
                "source_record_id": str(row["pair_id"]),
                "publication": f"wwPDB entries {wt_pdb} and {mut_pdb}",
                "DOI/PMID": "",
                "WT_PDB": wt_pdb,
                "MUT_PDB": mut_pdb,
                "protein_chain_WT": wt_chain,
                "protein_chain_MUT": mut_chain,
                "dna_chain_WT": "DNA",
                "dna_chain_MUT": "DNA",
                "mutation_original_residue": wt_aa,
                "mutation_position": pos,
                "mutation_new_residue": mut_aa,
                "mutation_string": mut_str,
                "mutation_type": "protein_single_point",
                "measured_delta_delta_G": np.nan,
                "affinity_measurement": "Structural Observation",
                "experimental_method": method_map.get(wt_pdb, "x-ray diffraction"),
                "WT_resolution": res_map.get(wt_pdb, np.nan),
                "MUT_resolution": res_map.get(mut_pdb, np.nan),
                "source_date": date_map.get(wt_pdb, ""),
                "confidence": 1.0,
                "candidate_type": "TYPE A",
                "biological_mutation_key": bio_key
            })

    # -------------------------------------------------------------
    # Source B: Structure Inventory Tier C (Computational Mutant Structures)
    # -------------------------------------------------------------
    if inv_path.exists():
        tier_c = inv[inv["tier"] == "Tier C"].copy()
        print(f"Loading {len(tier_c)} Tier C computational pairs from structure_inventory...")
        for idx, row in tier_c.iterrows():
            wt_pdb = str(row["wt_pdb"]).upper()
            mut_pdb = str(row["mut_pdb"]).upper() if pd.notna(row["mut_pdb"]) else wt_pdb
            pos = int(row["pos"]) if pd.notna(row["pos"]) else np.nan
            wt_aa = str(row["wt_aa"]).upper()
            mut_aa = str(row["mut_aa"]).upper()
            wt_chain = str(row["wt_chain"])
            mut_chain = str(row["mut_chain"])
            mut_str = f"{wt_aa}{pos}{mut_aa}" if pd.notna(pos) else ""
            bio_key = f"{wt_pdb}_{wt_chain}_{pos}_{wt_aa}_{mut_aa}"
            cand_id = f"CAND_COMP_{idx:05d}"

            candidates.append({
                "candidate_id": cand_id,
                "source_database": "Computational_Refinement_Engine",
                "source_record_id": str(row["pair_id"]),
                "publication": "Computational relaxation / rotamer model",
                "DOI/PMID": "",
                "WT_PDB": wt_pdb,
                "MUT_PDB": mut_pdb,
                "protein_chain_WT": wt_chain,
                "protein_chain_MUT": mut_chain,
                "dna_chain_WT": "DNA",
                "dna_chain_MUT": "DNA",
                "mutation_original_residue": wt_aa,
                "mutation_position": pos,
                "mutation_new_residue": mut_aa,
                "mutation_string": mut_str,
                "mutation_type": "protein_single_point",
                "measured_delta_delta_G": np.nan,
                "affinity_measurement": "Computational In-Silico Perturbation",
                "experimental_method": "In-silico sidechain refinement",
                "WT_resolution": res_map.get(wt_pdb, np.nan),
                "MUT_resolution": np.nan,
                "source_date": date_map.get(wt_pdb, ""),
                "confidence": 0.6,
                "candidate_type": "TYPE B",
                "biological_mutation_key": bio_key
            })

    # -------------------------------------------------------------
    # Source C: Mutation Observations (ProNAB, SAMPDI, PnBACE, PEMPNI, PDA-MutPred)
    # -------------------------------------------------------------
    obs_path = Path("data/unified_2026/mutation_observations.csv")
    if obs_path.exists():
        obs = pd.read_csv(obs_path)
        print(f"Loading {len(obs)} affinity / literature mutation observations...")
        
        # Build set of Tier A keys to annotate overlap
        exp_keys = set(c["biological_mutation_key"] for c in candidates if c["candidate_type"] == "TYPE A")

        for idx, row in obs.iterrows():
            wt_pdb = str(row["pdb_id"]).upper()
            wt_chain = str(row["chain_id"]) if pd.notna(row["chain_id"]) else ""
            pos = int(row["pos"]) if pd.notna(row["pos"]) else np.nan
            wt_aa = str(row["wt_entity"]).upper() if pd.notna(row["wt_entity"]) else ""
            mut_aa = str(row["mut_entity"]).upper() if pd.notna(row["mut_entity"]) else ""
            mut_str = str(row["mutation_canonical"]) if pd.notna(row["mutation_canonical"]) else f"{wt_aa}{pos}{mut_aa}"
            bio_key = str(row["biological_mutation_key"]) if pd.notna(row["biological_mutation_key"]) else f"{wt_pdb}_{wt_chain}_{pos}_{wt_aa}_{mut_aa}"
            cand_id = f"CAND_AFF_{idx:05d}"
            
            # Check if this mutation also has an experimental pair
            cand_type = "TYPE A" if bio_key in exp_keys else "TYPE C"
            
            doi_pmid = ""
            if pd.notna(row.get("pmid")) and str(row.get("pmid")).strip() != "":
                doi_pmid += f"PMID:{row['pmid']} "
            if pd.notna(row.get("doi")) and str(row.get("doi")).strip() != "":
                doi_pmid += f"DOI:{row['doi']}"

            candidates.append({
                "candidate_id": cand_id,
                "source_database": str(row.get("dataset_name", "Affinity_Database")),
                "source_record_id": str(row.get("source_record_id", row.get("observation_id", ""))),
                "publication": str(row.get("pmid", row.get("doi", "Literature"))),
                "DOI/PMID": doi_pmid.strip(),
                "WT_PDB": wt_pdb,
                "MUT_PDB": "" if cand_type == "TYPE C" else wt_pdb,
                "protein_chain_WT": wt_chain,
                "protein_chain_MUT": "",
                "dna_chain_WT": str(row.get("partner_chain_ids", "DNA")),
                "dna_chain_MUT": "",
                "mutation_original_residue": wt_aa,
                "mutation_position": pos,
                "mutation_new_residue": mut_aa,
                "mutation_string": mut_str,
                "mutation_type": str(row.get("mutation_type", "protein_single_point")),
                "measured_delta_delta_G": float(row["raw_label"]) if pd.notna(row.get("raw_label")) else np.nan,
                "affinity_measurement": str(row.get("raw_label_definition", "Binding Affinity (Delta-Delta-G)")),
                "experimental_method": str(row.get("experimental_method", "Biophysical Assay")),
                "WT_resolution": res_map.get(wt_pdb, np.nan),
                "MUT_resolution": np.nan,
                "source_date": date_map.get(wt_pdb, ""),
                "confidence": 0.9 if cand_type == "TYPE A" else 0.8,
                "candidate_type": cand_type,
                "biological_mutation_key": bio_key
            })

    # Convert to DataFrame
    df_cand = pd.DataFrame(candidates)
    print(f"\nTotal raw candidate records compiled: {len(df_cand)}")
    print("Breakdown by Candidate Type:")
    print(df_cand["candidate_type"].value_counts(dropna=False))
    print("\nBreakdown by Source Database (Top 10):")
    print(df_cand["source_database"].value_counts().head(10))

    # Save to parquet and csv
    out_parquet = Path("data/structural/stage12_raw_candidate_mutations.parquet")
    out_csv = Path("reports/stage12_candidate_inventory.csv")
    
    df_cand.to_parquet(out_parquet, index=False)
    # Save first 5000 rows or summary to CSV to avoid huge file if needed, or entire CSV
    df_cand.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_parquet} ({len(df_cand)} rows, {len(df_cand.columns)} cols)")
    print(f"[SAVED] {out_csv} ({len(df_cand)} rows, {len(df_cand.columns)} cols)")

if __name__ == "__main__":
    main()

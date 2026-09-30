"""
14_deduplicate.py
Reconciles duplicate and near-duplicate observations across sources.
Calculates summary statistics (mean, median, std, MAD, range),
preserves all individual observations with observation_id,
and assigns mutations into Tier A (Gold Supervised) and Tier B (Silver Supervised).
Generates Parquet and CSV canonical tables.
"""

import os
import numpy as np
import pandas as pd

def compute_mad(arr):
    if len(arr) <= 1:
        return 0.0
    med = np.median(arr)
    return float(np.median(np.abs(arr - med)))

def deduplicate_and_tier():
    print("=== [STEP 14] Reconciling Duplicates & Constructing Gold/Silver Tiers ===")
    
    prot_val = pd.read_csv("data/unified_2026/validated_protein_mutations.csv")
    dna_val = pd.read_csv("data/unified_2026/validated_dna_mutations.csv")

    prot_val["mutation_class"] = "protein"
    dna_val["mutation_class"] = "dna"

    # Combine all validated observations
    combined_obs = pd.concat([prot_val, dna_val], ignore_index=True)
    combined_obs["observation_id"] = [f"OBS_{i:06d}" for i in range(len(combined_obs))]
    
    # Construct deterministic canonical keys
    canonical_keys = []
    bio_keys = []
    for _, r in combined_obs.iterrows():
        prefix = "P" if r["mutation_class"] == "protein" else "D"
        pdb = str(r["pdb_id"]).upper().strip()
        chain = str(r["chain_id"]).strip()
        mut_can = str(r["mutation_canonical"]).strip()
        canonical_keys.append(f"{prefix}_{pdb}_{chain}_{mut_can}")
        bio_keys.append(f"{prefix}_{pdb}_{mut_can}")

    combined_obs["canonical_mutation_key"] = canonical_keys
    combined_obs["biological_mutation_key"] = bio_keys

    # Ensure clean string casting for mixed columns to support parquet serialization
    str_cols = ["source_id", "source_record_id", "dataset_name", "pdb_id", "chain_id",
                "partner_chain_ids", "mutation_raw", "mutation_canonical", "mutation_type",
                "wt_entity", "mut_entity", "raw_label_unit", "raw_label_definition",
                "source_sign_convention", "normalization_formula", "label_status",
                "experimental_method", "pmid", "doi", "protein_qc_status", "dna_qc_status",
                "canonical_mutation_key", "biological_mutation_key"]
    for sc in str_cols:
        if sc in combined_obs.columns:
            combined_obs[sc] = combined_obs[sc].fillna("").astype(str)

    # Save full observations table
    out_obs_csv = "data/unified_2026/mutation_observations.csv"
    out_obs_parquet = "data/unified_2026/mutation_observations.parquet"
    combined_obs.to_csv(out_obs_csv, index=False)
    combined_obs.to_parquet(out_obs_parquet, index=False)
    print(f"Saved full mutation observations table: {out_obs_csv} and Parquet ({len(combined_obs)} records).")

    # Group by canonical mutation key
    grouped = combined_obs.groupby("canonical_mutation_key")
    
    reconciled_records = []
    duplicate_records = []

    for key, grp in grouped:
        labels = grp["normalized_label"].dropna().values
        n_obs = len(labels)
        
        mean_val = float(np.mean(labels)) if n_obs > 0 else 0.0
        med_val = float(np.median(labels)) if n_obs > 0 else 0.0
        std_val = float(np.std(labels, ddof=1)) if n_obs > 1 else 0.0
        mad_val = compute_mad(labels) if n_obs > 0 else 0.0
        range_val = float(np.max(labels) - np.min(labels)) if n_obs > 0 else 0.0

        sources = ";".join(sorted(grp["source_id"].astype(str).unique()))
        datasets = ";".join(sorted(grp["dataset_name"].astype(str).unique()))
        pmids = ";".join(sorted(grp["pmid"].dropna().astype(str).unique()))

        first = grp.iloc[0]
        mclass = first["mutation_class"]
        mtype = first["mutation_type"]
        pdb = first["pdb_id"]
        chain = first["chain_id"]
        partner_chains = first["partner_chain_ids"]
        mut_can = first["mutation_canonical"]
        wt = first["wt_entity"]
        pos = first["pos"]
        mut = first["mut_entity"]

        # Conflict check: large discrepancy among papers
        has_conflict = (std_val > 1.0) or (range_val > 1.5)
        
        # Tier assignment
        # Tier A: structure verified, unambiguous, no high-variance conflict
        if mclass == "protein":
            qc_status = str(first.get("protein_qc_status", ""))
        else:
            qc_status = str(first.get("dna_qc_status", ""))
            
        if "VERIFIED_GOLD" in qc_status and not has_conflict:
            tier = "Tier_A_Gold"
        else:
            tier = "Tier_B_Silver"

        rec = {
            "canonical_mutation_key": key,
            "biological_mutation_key": first["biological_mutation_key"],
            "mutation_class": mclass,
            "mutation_type": mtype,
            "pdb_id": pdb,
            "chain_id": chain,
            "partner_chain_ids": partner_chains,
            "mutation_canonical": mut_can,
            "wt_entity": wt,
            "pos": pos,
            "mut_entity": mut,
            "normalized_ddg_median": med_val,
            "normalized_ddg_mean": mean_val,
            "normalized_ddg_std": std_val,
            "normalized_ddg_mad": mad_val,
            "normalized_ddg_range": range_val,
            "observation_count": n_obs,
            "has_measurement_conflict": has_conflict,
            "dataset_tier": tier,
            "sources_combined": sources,
            "datasets_combined": datasets,
            "pmids_combined": pmids,
            "temperature_k": float(first.get("temperature_k", 298.15)),
            "ph": float(first.get("ph", 7.0)),
            "experimental_method": first.get("experimental_method", "Literature")
        }
        reconciled_records.append(rec)

        if n_obs > 1:
            duplicate_records.append({
                "canonical_mutation_key": key,
                "pdb_id": pdb,
                "mutation": mut_can,
                "observation_count": n_obs,
                "sources": sources,
                "labels_raw": list(grp["raw_label"].values),
                "labels_normalized": list(labels),
                "ddg_mean": mean_val,
                "ddg_median": med_val,
                "ddg_std": std_val,
                "ddg_range": range_val,
                "has_conflict": has_conflict
            })

    reconciled_df = pd.DataFrame(reconciled_records)
    dup_df = pd.DataFrame(duplicate_records)
    
    out_dup = "data/unified_2026/duplicate_groups.csv"
    dup_df.to_csv(out_dup, index=False)
    print(f"Saved duplicate groups summary to {out_dup} ({len(dup_df)} duplicated mutation keys reconciled).")

    str_cols_rec = ["canonical_mutation_key", "biological_mutation_key", "mutation_class", "mutation_type",
                    "pdb_id", "chain_id", "partner_chain_ids", "mutation_canonical", "wt_entity", "mut_entity",
                    "dataset_tier", "sources_combined", "datasets_combined", "pmids_combined", "experimental_method"]
    for c in str_cols_rec:
        if c in reconciled_df.columns:
            reconciled_df[c] = reconciled_df[c].fillna("").astype(str)

    # Split into Gold Protein, Gold DNA, Silver Mutations
    gold_prot = reconciled_df[(reconciled_df["dataset_tier"] == "Tier_A_Gold") & (reconciled_df["mutation_class"] == "protein")].copy()
    gold_dna = reconciled_df[(reconciled_df["dataset_tier"] == "Tier_A_Gold") & (reconciled_df["mutation_class"] == "dna")].copy()
    silver_muts = reconciled_df[reconciled_df["dataset_tier"] == "Tier_B_Silver"].copy()

    # Save CSV and Parquet for all canonical tables
    gold_prot.to_csv("data/unified_2026/protein_mutations_gold.csv", index=False)
    gold_prot.to_parquet("data/unified_2026/protein_mutations_gold.parquet", index=False)

    gold_dna.to_csv("data/unified_2026/dna_mutations_gold.csv", index=False)
    gold_dna.to_parquet("data/unified_2026/dna_mutations_gold.parquet", index=False)

    silver_muts.to_csv("data/unified_2026/mutations_silver.csv", index=False)
    silver_muts.to_parquet("data/unified_2026/mutations_silver.parquet", index=False)

    reconciled_df.to_csv("data/unified_2026/mutations_all.csv", index=False)
    reconciled_df.to_parquet("data/unified_2026/mutations_all.parquet", index=False)

    print(f"\n--- Canonical Supervised Tiers Summary ---")
    print(f"Tier A Gold Protein Mutations: {len(gold_prot)} across {gold_prot['pdb_id'].nunique()} PDB complexes")
    print(f"Tier A Gold DNA Mutations:     {len(gold_dna)} across {gold_dna['pdb_id'].nunique()} PDB complexes")
    print(f"Tier B Silver Mutations:       {len(silver_muts)} across {silver_muts['pdb_id'].nunique()} PDB complexes")
    print(f"Total Unique Mutations Pool:   {len(reconciled_df)} across {reconciled_df['pdb_id'].nunique()} PDB complexes\n")

    return reconciled_df, gold_prot, gold_dna, silver_muts


if __name__ == "__main__":
    deduplicate_and_tier()

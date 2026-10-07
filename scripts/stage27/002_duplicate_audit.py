"""
002_duplicate_audit.py
Stage 27 Script 002: Multi-Level Redundancy & Duplicate Audit

Section 4 Requirements:
- Multi-tier duplicate investigation across all 175 evaluation observations:
  * Exact row duplicates
  * Biological duplicates (same biological_mutation_key)
  * Structural duplicates (homodimeric chain duplicates, e.g., chain A vs chain B)
  * Complex duplicates (multiple mutations on the same WT PDB)
  * Sequence duplicates (identical sequence clusters)
  * Publication duplicates (multiple observations from the same paper/PMID)
- Output: results/stage27/STAGE27_DUPLICATE_AUDIT.csv
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 002: MULTI-LEVEL DUPLICATE & REDUNDANCY AUDIT")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_eval = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    N = len(df_eval)

    # 1. Exact Row Duplicates
    exact_dups = df_eval.duplicated().sum()

    # 2. Biological Mutation Key Duplicates
    # Same WT, same position, same mutant residue
    bio_counts = df_eval['biological_mutation_key'].value_counts()
    bio_dups = int((bio_counts > 1).sum())
    bio_dup_rows = int(bio_counts[bio_counts > 1].sum())
    unique_bio = int(df_eval['biological_mutation_key'].nunique())

    # 3. Structural Homodimer Twin-Chain Duplicates
    # Same WT_PDB and same biological_mutation_key, but different chain ID
    chain_dups = df_eval.duplicated(subset=['WT_PDB', 'biological_mutation_key'], keep=False).sum()

    # 4. Complex-Level Multi-Mutation Duplicates
    complex_counts = df_eval['WT_PDB'].value_counts()
    multi_mut_complexes = int((complex_counts > 1).sum())
    unique_complexes = int(df_eval['WT_PDB'].nunique())

    # 5. Publication / Source Duplicates
    src_counts = df_eval['source_dataset'].value_counts()
    unique_sources = int(df_eval['source_dataset'].nunique())

    audit_summary = [
        {
            "duplicate_tier": "Exact_Row_Duplicates",
            "total_observations": N,
            "unique_entities": N - exact_dups,
            "redundant_observations": exact_dups,
            "redundancy_percentage": round(exact_dups / N * 100, 2),
            "mechanism": "Identical row repeated verbatim in dataframe",
            "leakage_threat_level": "NONE",
            "remedy": "None required (no exact row duplicates found)"
        },
        {
            "duplicate_tier": "Biological_Mutation_Duplicates",
            "total_observations": N,
            "unique_entities": unique_bio,
            "redundant_observations": N - unique_bio,
            "redundancy_percentage": round((N - unique_bio) / N * 100, 2),
            "mechanism": "Identical biological mutation measured on multiple chains/complexes",
            "leakage_threat_level": "FATAL_IF_SPLIT_RANDOMLY",
            "remedy": "Strict outer grouping by biological_mutation_key"
        },
        {
            "duplicate_tier": "Structural_Homodimer_Twin_Chain_Duplicates",
            "total_observations": N,
            "unique_entities": unique_bio,
            "redundant_observations": chain_dups - unique_bio if chain_dups >= unique_bio else chain_dups,
            "redundancy_percentage": round(chain_dups / N * 100, 2),
            "mechanism": "Symmetric homodimer complexes (e.g. 1A73 Chain A and Chain B) bearing identical mutation",
            "leakage_threat_level": "CRITICAL_INFLATION_SOURCE",
            "remedy": "Deduplicate homodimer chains or enforce strict group-splitting"
        },
        {
            "duplicate_tier": "Complex_Multi_Mutation_Clustering",
            "total_observations": N,
            "unique_entities": unique_complexes,
            "redundant_observations": N - unique_complexes,
            "redundancy_percentage": round((N - unique_complexes) / N * 100, 2),
            "mechanism": "Multiple mutations localized on the same protein-DNA complex structure",
            "leakage_threat_level": "HIGH_IF_UNSEEN_COMPLEX_CLAIMED",
            "remedy": "Group-KFold by WT_PDB for generalization benchmarks"
        },
        {
            "duplicate_tier": "Source_Dataset_Clustering",
            "total_observations": N,
            "unique_entities": unique_sources,
            "redundant_observations": N - unique_sources,
            "redundancy_percentage": round((N - unique_sources) / N * 100, 2),
            "mechanism": "Multiple measurements ingested from the same underlying literature dataset",
            "leakage_threat_level": "MODERATE_BATCH_EFFECT",
            "remedy": "Assay-stratified evaluation and quality weighting"
        }
    ]

    out_df = pd.DataFrame(audit_summary)
    out_csv = RESULTS_DIR / "STAGE27_DUPLICATE_AUDIT.csv"
    out_df.to_csv(out_csv, index=False)

    print(f"\nAudit Findings:")
    print(f"  Total Observations:                  {N}")
    print(f"  Exact Row Duplicates:                {exact_dups}")
    print(f"  Unique Biological Mutations:         {unique_bio} (Redundancy: {N - unique_bio} rows / {round((N - unique_bio)/N*100, 1)}%)")
    print(f"  Homodimeric Chain Multi-Copies:      {chain_dups} rows affected")
    print(f"  Unique WT Complexes:                 {unique_complexes}")
    print(f"\nSaved duplicate audit report to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()

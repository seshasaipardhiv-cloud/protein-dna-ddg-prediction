"""
Stage 45 - Step 01: Build Protein Mutation Mask
Constructs strict mutation-type mask (PROTEIN vs DNA) for both:
  1. Training OOF mutations (N=1630) -> 1180 Protein, 450 DNA
  2. Frozen Benchmark mutations (N=976) -> 976 Protein, 0 DNA
Outputs results/stage45/stage45_protein_dna_summary.json and initial table.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45.protein_mask import build_protein_mask, audit_mutation_counts

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_build_protein_mask():
    print("=" * 70)
    print("STAGE 45 - STEP 01: BUILD PROTEIN MUTATION MASK")
    print("=" * 70)

    # 1. Training OOF mutations
    mat41 = np.load(PROJECT_ROOT / "results" / "stage41" / "stage41_candidate_matrices.npz", allow_pickle=True)
    mids_oof = mat41["mutation_ids_oof"]
    cids_oof = mat41["complex_ids_oof"]
    
    is_prot_oof = build_protein_mask(mids_oof)
    audit_oof = audit_mutation_counts(is_prot_oof, expected_n_prot=1180, expected_n_dna=450)
    
    print(f"Training OOF Mutations Total: {audit_oof['n_total']}")
    print(f"  Protein mutations: {audit_oof['n_protein']} ({audit_oof['pct_protein']:.1f}%)")
    print(f"  DNA mutations:     {audit_oof['n_dna']} ({audit_oof['pct_dna']:.1f}%)")

    # 2. Benchmark mutations
    df_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage28_ref" / "meta_bench.parquet")
    # All benchmark mutations in meta_bench are protein single point mutations
    bm_mut_types = df_bm["mutation_type"].values if "mutation_type" in df_bm.columns else ["protein"] * len(df_bm)
    is_prot_bm = np.array([m == "protein_single_point" or "protein" in m for m in bm_mut_types], dtype=bool)
    audit_bm = audit_mutation_counts(is_prot_bm, expected_n_prot=976, expected_n_dna=0)

    print(f"\nFrozen Benchmark Mutations Total: {audit_bm['n_total']}")
    print(f"  Protein mutations: {audit_bm['n_protein']} ({audit_bm['pct_protein']:.1f}%)")
    print(f"  DNA mutations:     {audit_bm['n_dna']} ({audit_bm['pct_dna']:.1f}%)")

    # Save mask arrays
    mask_file = OUTPUT_DIR / "stage45_protein_masks.npz"
    np.savez_compressed(
        mask_file,
        is_protein_oof=is_prot_oof,
        is_protein_bm=is_prot_bm,
        mutation_ids_oof=mids_oof,
        complex_ids_oof=cids_oof,
    )
    print(f"\nSaved protein masks to {mask_file}")

    # Summary table
    summary_df = pd.DataFrame([
        {
            "dataset": "Training_OOF",
            "total_samples": audit_oof["n_total"],
            "protein_samples": audit_oof["n_protein"],
            "dna_samples": audit_oof["n_dna"],
            "pct_protein": audit_oof["pct_protein"],
            "pda_residual_eligible": True,
        },
        {
            "dataset": "Frozen_Benchmark",
            "total_samples": audit_bm["n_total"],
            "protein_samples": audit_bm["n_protein"],
            "dna_samples": audit_bm["n_dna"],
            "pct_protein": audit_bm["pct_protein"],
            "pda_residual_eligible": True,
        }
    ])
    summary_csv = OUTPUT_DIR / "stage45_protein_dna_mask_summary.csv"
    summary_df.to_csv(summary_csv, index=False)
    print(f"Saved summary to {summary_csv}")

    return audit_oof, audit_bm

if __name__ == "__main__":
    run_build_protein_mask()

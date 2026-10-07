"""
002_clean_feature_pipeline.py
Stage 28 Script 002: Clean-Room Feature Engineering Pipeline & Manifest

Section 5, 12, & 13 Requirements:
- Assemble legitimate pre-experimental features strictly available before mutant measurement:
  1. Mutation Chemistry Branch (9 static physicochemical deltas + 3 non-linear terms)
  2. WT Structural Context Branch (WT contacts, min DNA distance)
  3. Validated Structural Auxiliary Predictions (G4, V0, R3 inferred strictly from WT tokens)
  4. Counterfactual Interaction Terms (WT context x mutation delta interactions)
- Prohibit all 6 post-mutation experimental structural difference features:
  delta_contacts, contacts_lost, contacts_gained, delta_hbonds, ca_displacement, internal_deformation
- Outputs:
  * results/stage28/STAGE28_FEATURE_MANIFEST.json
  * results/stage28/STAGE28_CLEAN_FEATURE_MATRIX.parquet (Aligned with Master Dataset)
"""

import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"

def main():
    print("=" * 80)
    print("STAGE 28 - SCRIPT 002: CLEAN-ROOM FEATURE ENGINEERING PIPELINE")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Primary Stage 23 Feature Representations & WT Crystal Metrics
    df23 = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet")
    df15 = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage15_m3_structure_ddg.parquet")
    wt_cols = ['pair_id', 'INPUT_WT_contacts_total', 'INPUT_WT_hbonds_total', 'INPUT_WT_min_dna_dist']
    df23_wt = df23.merge(df15[wt_cols], on='pair_id', how='left')

    df_master = pd.read_csv(RESULTS_DIR / "STAGE28_MASTER_DATASET.csv")

    # Match by pair_id
    df_clean = df_master.merge(df23_wt, on='pair_id', how='left', suffixes=('', '_stage23'))

    # Fill missing WT physical context with medians
    df_clean['INPUT_WT_contacts_total'] = df_clean['INPUT_WT_contacts_total'].fillna(df_clean['INPUT_WT_contacts_total'].median())
    df_clean['INPUT_WT_hbonds_total'] = df_clean['INPUT_WT_hbonds_total'].fillna(df_clean['INPUT_WT_hbonds_total'].median())
    df_clean['INPUT_WT_min_dna_dist'] = df_clean['INPUT_WT_min_dna_dist'].fillna(df_clean['INPUT_WT_min_dna_dist'].median())

    # Base Chemistry deltas
    CHEM_BASE = [
        'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
        'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
        'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
    ]

    # Non-linear chemistry terms
    df_clean['abs_delta_vol'] = df_clean['INPUT_MUT_delta_vol'].abs()
    df_clean['abs_delta_charge'] = df_clean['INPUT_MUT_delta_charge'].abs()
    df_clean['charge_inversion'] = ((df_clean['INPUT_MUT_delta_charge'].abs() >= 1.5) &
                                    ((df_clean['wild_type_residue'].isin(['R', 'K']) & df_clean['mutant_residue'].isin(['D', 'E'])) |
                                     (df_clean['wild_type_residue'].isin(['D', 'E']) & df_clean['mutant_residue'].isin(['R', 'K'])))).astype(float)
    CHEM_EXTENDED = ['abs_delta_vol', 'abs_delta_charge', 'charge_inversion']

    # WT Structural Context (WT coordinates only)
    WT_STRUCT = ['INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']

    # Auxiliary Model Predictions (Inferred strictly from WT tokens and mutation identity)
    AUX_PRED = [
        'g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma',
        'v0_pred_deform', 'v0_sigma', 'r3_pred_deform'
    ]

    # Counterfactual Interaction Terms (Z_WT x Delta_mutation)
    df_clean['cf_charge_x_wt_contacts'] = df_clean['INPUT_MUT_delta_charge'] * df_clean['INPUT_WT_contacts_total']
    df_clean['cf_vol_x_dna_dist'] = df_clean['INPUT_MUT_delta_vol'] * df_clean['INPUT_WT_min_dna_dist']
    df_clean['cf_hydro_x_prob_loss'] = df_clean['INPUT_MUT_delta_hydro'] * df_clean['g4_prob_loss']
    df_clean['cf_deform_x_prob_loss'] = df_clean['g4_pred_deform'] * df_clean['g4_prob_loss']
    df_clean['cf_charge_x_prob_loss'] = df_clean['INPUT_MUT_delta_charge'] * df_clean['g4_prob_loss']

    CF_TERMS = [
        'cf_charge_x_wt_contacts', 'cf_vol_x_dna_dist', 'cf_hydro_x_prob_loss',
        'cf_deform_x_prob_loss', 'cf_charge_x_prob_loss'
    ]

    ALL_CLEAN_FEATURE_NAMES = CHEM_BASE + CHEM_EXTENDED + WT_STRUCT + AUX_PRED + CF_TERMS

    # Verify that NONE of the forbidden post-mutation experimental structural difference features are present
    FORBIDDEN_POST_MUT_FEATURES = [
        'delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds',
        'ca_displacement', 'internal_deformation'
    ]
    for feat in FORBIDDEN_POST_MUT_FEATURES:
        assert feat not in ALL_CLEAN_FEATURE_NAMES, f"Fatal error: Forbidden feature {feat} in clean manifest!"

    # Build Feature Manifest
    manifest = {
        "manifest_name": "Stage 28 Clean-Room Pre-Experimental Feature Manifest",
        "total_clean_features": len(ALL_CLEAN_FEATURE_NAMES),
        "inference_boundary": "STRICTLY_AVAILABLE_BEFORE_EXPERIMENT (WT_ONLY + IN_SILICO_MUTATION)",
        "feature_categories": {
            "chemistry_base": CHEM_BASE,
            "chemistry_extended": CHEM_EXTENDED,
            "wt_structural_context": WT_STRUCT,
            "auxiliary_structural_predictions": AUX_PRED,
            "counterfactual_interactions": CF_TERMS
        },
        "prohibited_features_verified_excluded": FORBIDDEN_POST_MUT_FEATURES,
        "feature_list": ALL_CLEAN_FEATURE_NAMES
    }

    manifest_path = RESULTS_DIR / "STAGE28_FEATURE_MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Save Clean Feature Matrix aligned with Master Dataset
    keep_cols = [
        'observation_id', 'pair_id', 'biological_mutation_key', 'WT_PDB', 'complex_id',
        'structural_cluster', 'protein_family', 'measured_delta_delta_G',
        'is_symmetric_homodimer_copy'
    ] + ALL_CLEAN_FEATURE_NAMES

    clean_matrix = df_clean[keep_cols].copy()
    matrix_path = RESULTS_DIR / "STAGE28_CLEAN_FEATURE_MATRIX.parquet"
    clean_matrix.to_parquet(matrix_path, index=False)

    print(f"Constructed STAGE28_FEATURE_MANIFEST.json with {len(ALL_CLEAN_FEATURE_NAMES)} clean features.")
    print(f"Generated STAGE28_CLEAN_FEATURE_MATRIX.parquet with shape {clean_matrix.shape}.")
    print("Verified zero post-mutation experimental structural features present.")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
Stage 96 - Script 03: Build Multi-View Structural Representation
Author: Antigravity AI
Date: October 2026

Mission:
Assemble the 7 structural views into a unified multi-view feature representation for all
2,156 mutations (1,180 development + 976 benchmark):
- View 1: Local atomic neighborhood density
- View 2: Specific residue-to-base interaction graph (A, T, G, C)
- View 3: Distance-field & Debye-Huckel electrostatics
- View 4: Interface geometry, SASA, and burial
- View 5: WT -> MUT physical transition deltas (volume, charge, donors, acceptors, cavity)
- View 6: DNA geometry & groove proximity
- View 7: Conformer ensemble statistics across controlled perturbation families A-E

Outputs:
- results/stage96/STAGE96_MULTIVIEW_REPRESENTATION.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 03: BUILD MULTI-VIEW STRUCTURAL REPRESENTATION")
    print("=" * 80)
    
    dev_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    bm_path = "data/stage94_benchmark_features.parquet"
    conf_path = "results/stage96/STAGE96_CONFORMER_STATS.parquet"
    
    assert os.path.exists(dev_path), f"Missing {dev_path}"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    assert os.path.exists(conf_path), f"Missing {conf_path}"
    
    df_dev = pd.read_parquet(dev_path)
    df_bm = pd.read_parquet(bm_path)
    df_conf = pd.read_parquet(conf_path)
    
    df_dev["cohort"] = "DEVELOPMENT"
    df_bm["cohort"] = "BENCHMARK"
    
    # Common core columns across dev and benchmark
    view_1_cols = ["dna_heavy_within_3A", "dna_heavy_within_3_5A", "dna_heavy_within_4A", "dna_heavy_within_5A", "close_contact_crowding"]
    view_2_cols = ["contact_count_A", "contact_count_T", "contact_count_G", "contact_count_C", "n_contacted_bases", "is_direct_base_contact"]
    view_3_cols = ["min_base_dist", "min_phosphate_dist", "debye_huckel_dna_field", "delta_elec_dna_field", "n_phosphates_within_6A"]
    view_4_cols = ["wt_sasa", "mut_sasa", "delta_sasa", "burial_frac", "n_contacted_phosphates"]
    view_5_cols = ["delta_volume", "abs_delta_volume", "delta_charge", "delta_donors", "delta_acceptors", "buried_volume_loss", "severe_truncation_flag", "bulk_increase_in_core", "bulk_increase_facing_dna"]
    view_6_cols = ["base_proximity_score", "phosphate_proximity_score", "dna_proximity_score", "base_contact_density"]
    
    all_view_cols = view_1_cols + view_2_cols + view_3_cols + view_4_cols + view_5_cols + view_6_cols
    
    df_dev_sub = df_dev[["cohort", "complex_id"] + all_view_cols].copy()
    df_bm_sub = df_bm[["cohort", "complex_id"] + all_view_cols].copy()
    
    df_combined = pd.concat([df_dev_sub, df_bm_sub], ignore_index=True)
    
    # Merge Conformer View (View 7)
    view_7_cols = [
        "conf_mean_base_dist", "conf_std_base_dist", "conf_mean_phos_dist", "conf_std_phos_dist",
        "conf_mean_burial", "conf_std_burial", "conf_mean_dh_field", "conf_std_dh_field",
        "conf_mean_crowding", "conf_std_crowding", "conf_max_drift", "conf_stability_score",
        "conf_contact_preservation_ratio"
    ]
    for c in view_7_cols:
        df_combined[c] = df_conf[c].values
        
    print(f"Combined multi-view representation table: {df_combined.shape}")
    print(f"  Views 1-6 columns: {len(all_view_cols)}")
    print(f"  View 7 (Conformer stats): {len(view_7_cols)}")
    print(f"  Total multi-view features: {len(all_view_cols) + len(view_7_cols)}")
    
    out_parquet = "results/stage96/STAGE96_MULTIVIEW_REPRESENTATION.parquet"
    df_combined.to_parquet(out_parquet, index=False)
    print(f"Saved multi-view representation -> {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 14: BENCHMARK-INDEPENDENT TARGET DOMAIN DIAGNOSTICS (UNLABELED)
Author: Antigravity AI
Date: October 2026

Mission:
Perform clean-room target-domain structural diagnostics (Zero Benchmark Target Labels):
  1. Compare Development (N = 1,180) vs Benchmark (N = 976) structural distributions:
     - Water bridge density & hydration-shell occupancy (TW)
     - DNA multi-scale deformation & decay length (TD)
     - Long-range electrostatic field & phosphate proximity (TE)
     - Allosteric path length & network conductance (TA)
  2. Compute distributional alignment metrics:
     - Mean & standard deviation in Dev vs Benchmark
     - Kolmogorov-Smirnov (KS) distance D and p-value
     - Wasserstein-1 transport distance
     - Manifold support coverage ratio (% of benchmark within dev min-max bounds)
  3. Verify that the new operator representations provide genuine structural support
     without requiring artificial distribution collapsing (e.g. CORAL).

Output:
  - results/stage98/STAGE98_TARGET_DOMAIN_DIAGNOSTICS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 14: TARGET DOMAIN DIAGNOSTICS (UNLABELED)")
    print("=" * 80)
    
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    assert os.path.exists(op_path), f"Missing {op_path}"
    df_all = pd.read_parquet(op_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    bm_mask = (df_all["cohort"] == "BENCHMARK").values
    
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    df_bm = df_all.loc[bm_mask].copy().reset_index(drop=True)
    
    print(f"Loaded {len(df_dev)} development mutations and {len(df_bm)} benchmark mutations.")
    print("CLEAN-ROOM NOTICE: Benchmark experimental target labels (y_true) are NOT accessed.")
    
    # Representative operator features to audit across domains
    diag_features = [
        # Hydration (TW)
        ("Hydration: First Shell Occupancy", "ctx_first_shell_occupancy"),
        ("Hydration: Water Bridges Count", "ctx_water_bridges_count"),
        ("Hydration: Residence Proxy", "ctx_water_residence_proxy"),
        ("Hydration: Delta H_release", "trans_delta_h_release"),
        ("Hydration: Delta Entropy Proxy", "trans_delta_entropy_proxy"),
        # DNA Indirect Readout (TD)
        ("DNA: Min Distance to DNA", "ctx_dna_min_distance"),
        ("DNA: Dinucleotide Flexibility", "ctx_dna_dinuc_flexibility"),
        ("DNA: Sequence GC Content", "ctx_dna_gc_content"),
        ("DNA: Decay Length Lambda", "ctx_dna_decay_length"),
        ("DNA: Delta Prop Amplitude", "trans_delta_dna_prop_amplitude"),
        # Electrostatic Propagation (TE)
        ("Elec: Background Potential", "ctx_elec_bg_total_potential"),
        ("Elec: Phosphates within 12A", "ctx_elec_n_phosphates_12A"),
        ("Elec: Delta Local Field", "trans_delta_elec_local_field"),
        ("Elec: Delta DNA Backbone Attraction", "trans_delta_elec_dna_backbone_coupling"),
        # Allosteric Graph (TA)
        ("Allosteric: Shortest Path to DNA", "ctx_allosteric_shortest_path_dna"),
        ("Allosteric: Mutation Degree", "ctx_allosteric_mut_degree"),
        ("Allosteric: Propagated Transmission", "ctx_allosteric_propagated_transmission"),
        ("Allosteric: Delta Propagated Impact", "trans_delta_allosteric_propagated_impact")
    ]
    
    records = []
    for label, col in diag_features:
        if col not in df_all.columns:
            continue
            
        vals_dev = df_dev[col].values
        vals_bm = df_bm[col].values
        
        mu_dev = float(np.mean(vals_dev))
        sd_dev = float(np.std(vals_dev))
        mu_bm = float(np.mean(vals_bm))
        sd_bm = float(np.std(vals_bm))
        
        # KS test
        ks_stat, ks_pval = ks_2samp(vals_dev, vals_bm)
        
        # Wasserstein distance
        w_dist = float(wasserstein_distance(vals_dev, vals_bm))
        
        # Support coverage: % of benchmark samples falling within [min_dev, max_dev]
        min_dev, max_dev = np.min(vals_dev), np.max(vals_dev)
        in_bounds = (vals_bm >= min_dev - 1e-6) & (vals_bm <= max_dev + 1e-6)
        coverage_pct = float(np.mean(in_bounds) * 100)
        
        records.append({
            "Channel / Feature": label,
            "Dev Mean (SD)": f"{mu_dev:.3f} ({sd_dev:.3f})",
            "Bench Mean (SD)": f"{mu_bm:.3f} ({sd_bm:.3f})",
            "KS Distance D": float(ks_stat),
            "KS p-value": float(ks_pval),
            "Wasserstein W1": w_dist,
            "Manifold Support Coverage (%)": coverage_pct
        })
        
    df_diag = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("STAGE 98 TARGET DOMAIN DIAGNOSTICS (Development vs Benchmark):")
    print(df_diag.to_string(index=False))
    print("=" * 80)
    
    out_path = "results/stage98/STAGE98_TARGET_DOMAIN_DIAGNOSTICS.csv"
    df_diag.to_csv(out_path, index=False)
    print(f"\nSaved target domain diagnostics to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()

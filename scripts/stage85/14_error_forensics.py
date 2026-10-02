"""
Stage 85 - Script 14: Error Forensics and Major Scientific Failure Analysis
Executes Section 17 & 21:
- Identifies Stage 76's highest-error mutations (|e_76| >= 2.0) on the development pool
- Determines whether Stage 76 failures correlate with identifiable physical transition signatures:
  * Structural transition magnitude
  * Net energy transition
  * Graph rewiring ratio
  * DNA deformation
  * Conformer agreement
  * Physical consistency
  * Dominant biophysical mechanism
- Evaluates transition coordinate distribution shifts between development and benchmark
Outputs:
  results/stage85/STAGE85_ERROR_FORENSICS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 85 - Step 14: Error Forensics & Major Scientific Failure Analysis ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Tail Analysis, Transitions, Energy, Consistency, and Mechanism tables
    df_tail = pd.read_csv("results/stage85/STAGE85_TAIL_ANALYSIS.csv")
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_cons = pd.read_csv("results/stage85/STAGE85_CONSISTENCY.csv")
    df_conf = pd.read_csv("results/stage85/STAGE85_CONFORMER_STATS.csv")
    df_mech = pd.read_csv("results/stage85/STAGE85_MECHANISM_CLUSTERS.csv")
    
    dev_mask = (df_trans['split'] == 'dev').values
    bench_mask = (df_trans['split'] == 'benchmark').values
    
    df_trans_dev = df_trans[dev_mask].reset_index(drop=True)
    df_energy_dev = df_energy[dev_mask].reset_index(drop=True)
    df_cons_dev = df_cons[dev_mask].reset_index(drop=True)
    df_conf_dev = df_conf[dev_mask].reset_index(drop=True)
    df_mech_dev = df_mech[dev_mask].reset_index(drop=True)
    
    # 2. Divide into High-Error vs Normal-Error Cohorts
    abs_e = np.abs(df_tail['error_stage76'].values)
    is_high_error = (abs_e >= 2.0)
    
    n_high = np.sum(is_high_error)
    n_norm = np.sum(~is_high_error)
    
    print(f"  Stage 76 Error Cohorts: {n_high} High-Error (|e| >= 2) vs {n_norm} Normal/Moderate (|e| < 2)")
    
    # Analyze Feature Profiles
    metrics = [
        ("Structural Transition Magnitude", df_trans_dev['delta_coord_norm']),
        ("Sidechain Displacement (A)", df_trans_dev['delta_sc_disp']),
        ("DNA Deformation (A)", df_trans_dev['delta_dna_disp']),
        ("Graph Rewiring Ratio", df_trans_dev['graph_rewiring_ratio']),
        ("Energy Transition Norm", df_energy_dev['energy_trans_norm']),
        ("Net Energy Shift", df_energy_dev['net_energy_sum']),
        ("Physical Consistency", df_cons_dev['physical_transition_consistency']),
        ("Conformer Reliability", df_conf_dev['conformer_reliability_factor']),
        ("Mechanism Confidence", df_mech_dev['mechanism_confidence'])
    ]
    
    forensic_records = []
    print("\n  PHYSICAL TRANSITION PROFILE: HIGH-ERROR vs NORMAL-ERROR COHORTS")
    print(f"  {'Metric':35s} | {'High-Error (|e|>=2)':20s} | {'Normal (|e|<2)':20s} | {'Shift / Ratio':15s}")
    print("  " + "-"*95)
    
    for mname, s in metrics:
        vals_high = s[is_high_error].values
        vals_norm = s[~is_high_error].values
        
        m_high = float(np.mean(vals_high))
        m_norm = float(np.mean(vals_norm))
        ratio = float(m_high / (m_norm + 1e-4))
        
        forensic_records.append({
            "Metric": mname,
            "High_Error_Mean": m_high,
            "Normal_Error_Mean": m_norm,
            "Ratio_High_to_Normal": ratio,
            "Associated_With_Failure": "YES" if abs(ratio - 1.0) > 0.15 else "NO"
        })
        print(f"  {mname:35s} | {m_high:20.4f} | {m_norm:20.4f} | {ratio:15.2f}")
        
    print("="*95)
    
    # Mechanism Distribution in High-Error Cohort
    print("\n  MECHANISM ENRICHMENT IN STAGE 76 HIGH-ERROR COHORT:")
    mech_high = df_mech_dev[is_high_error]['discovered_mechanism_name'].value_counts(normalize=True) * 100
    mech_norm = df_mech_dev[~is_high_error]['discovered_mechanism_name'].value_counts(normalize=True) * 100
    
    df_mech_comp = pd.DataFrame({"High_Error_Pct": mech_high, "Normal_Error_Pct": mech_norm}).fillna(0)
    df_mech_comp['Enrichment_Ratio'] = df_mech_comp['High_Error_Pct'] / (df_mech_comp['Normal_Error_Pct'] + 1e-4)
    print(df_mech_comp)
    
    # 3. Domain Shift Analysis (Dev vs Benchmark)
    print("\n  DOMAIN SHIFT AUDIT (DEV vs BENCHMARK TRANSITIONS):")
    df_trans_b = df_trans[bench_mask].reset_index(drop=True)
    df_energy_b = df_energy[bench_mask].reset_index(drop=True)
    
    shift_disp = float(df_trans_b['delta_sc_disp'].mean() / df_trans_dev['delta_sc_disp'].mean())
    shift_energy = float(df_energy_b['energy_trans_norm'].mean() / df_energy_dev['energy_trans_norm'].mean())
    print(f"    Sidechain Displacement Shift (Bench / Dev): {shift_disp:.3f}")
    print(f"    Energy Transition Norm Shift (Bench / Dev): {shift_energy:.3f}")
    
    df_out = pd.DataFrame(forensic_records)
    out_csv = "results/stage85/STAGE85_ERROR_FORENSICS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()

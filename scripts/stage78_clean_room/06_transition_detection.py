"""
Stage 78 - Script 06: Interpretable Structural Transition Event Classifier
Identifies physical conformational transitions:
  - Cavity collapse / cavity formation
  - Side-chain steric repacking / clash relief
  - DNA phosphate backbone strain / deformation
  - Major/minor groove compression / widening
  - Hydration expulsion / trapping
Analyzes how much Stage 76 baseline residual variance on Development is concentrated
in each transition class to answer:
  "Are large errors caused by hidden conformational-state changes that static models cannot observe?"
Outputs:
  results/stage78/STAGE78_TRANSITION_CLASSES.csv
"""
import os
import json
import numpy as np
import pandas as pd

def classify_transition(row):
    clash = row.get('clash_relief', 0.0)
    p_disp = row.get('phosphate_displacement_mean', 0.0)
    g_width = row.get('delta_groove_width', 0.0)
    bend = row.get('delta_dna_bend_angle', 0.0)
    hyd = row.get('delta_hydration_relaxed', 0.0)
    rmsd_rel = row.get('rmsd_relaxed_raw', 0.0)
    
    # Priority-based physical state transitions
    if clash > 0.40:
        return "Severe Steric Repacking"
    elif p_disp > 0.35:
        return "Phosphate Backbone Strain"
    elif bend > 2.5:
        return "DNA Helical Bending"
    elif g_width < -0.30:
        return "Groove Compression"
    elif g_width > 0.30:
        return "Groove Widening"
    elif hyd < -2.5:
        return "Hydration Expulsion"
    elif hyd > 1.5:
        return "Hydration Trapping"
    elif rmsd_rel > 0.30:
        return "Backbone Conformation Shift"
    else:
        return "Minimal Perturbation"

def main():
    print("=== Stage 78 - Step 06: Structural Transition Event Classification ===")
    os.makedirs("results/stage78", exist_ok=True)
    
    # Load development dataset
    df_dev = pd.read_parquet("results/stage78/stage78_development_only.parquet")
    print(f"  Loaded development dataset: {df_dev.shape}")
    
    # Classify each mutation into physical transition classes
    df_dev['transition_class'] = df_dev.apply(classify_transition, axis=1)
    
    # Load unlabeled benchmark features for transition mapping
    df_bench = pd.read_parquet("data/stage78_secure_benchmark/benchmark_features.parquet")
    df_bench['transition_class'] = df_bench.apply(classify_transition, axis=1)
    
    # Development Residual Concentration Analysis (Legitimate Development-Only)
    e76_dev = df_dev['e_stage76'].values
    total_dev_sse = float(np.sum(e76_dev**2))
    
    analysis_records = []
    print("\n  Conformational Transition Distribution & Residual Concentration (Development):")
    print(f"    {'Transition Class':<30s} {'Count':<8s} {'Pct':<8s} {'Mean |e|':<10s} {'SSE':<10s} {'SSE Share':<10s}")
    
    for t_class, grp in df_dev.groupby('transition_class'):
        count = len(grp)
        pct = (count / len(df_dev)) * 100.0
        e_grp = grp['e_stage76'].values
        grp_sse = float(np.sum(e_grp**2))
        sse_share = (grp_sse / total_dev_sse) * 100.0
        mean_abs_e = float(np.mean(np.abs(e_grp)))
        extreme_2_cnt = int(np.sum(np.abs(e_grp) >= 2.0))
        
        analysis_records.append({
            "transition_class": t_class,
            "dev_count": count,
            "dev_pct": round(pct, 2),
            "mean_abs_error": round(mean_abs_e, 4),
            "dev_sse": round(grp_sse, 4),
            "sse_share_pct": round(sse_share, 2),
            "extreme_tail_count_ge_2": extreme_2_cnt
        })
        print(f"    {t_class:<30s} {count:<8d} {pct:6.2f}% {mean_abs_e:8.4f}   {grp_sse:8.2f}   {sse_share:6.2f}%")
        
    df_analysis = pd.DataFrame(analysis_records)
    out_csv = "results/stage78/STAGE78_TRANSITIONS.csv"
    df_analysis.to_csv(out_csv, index=False)
    df_analysis.to_csv("results/stage78/STAGE78_TRANSITION_CLASSES.csv", index=False)
    print(f"\n  Saved {out_csv}")
    
    # Save per-mutation transition assignments
    df_assignments = pd.concat([
        df_dev[['entry_idx', 'complex_id', 'wild_type', 'mutant', 'transition_class']].assign(split='dev'),
        df_bench[['entry_idx', 'complex_id', 'wild_type', 'mutant', 'transition_class']].assign(split='benchmark')
    ], ignore_index=True)
    df_assignments.to_parquet("results/stage78/stage78_mutation_transitions.parquet", index=False)
    print("  Saved results/stage78/stage78_mutation_transitions.parquet")

if __name__ == "__main__":
    main()

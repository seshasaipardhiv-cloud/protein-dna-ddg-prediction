"""
Stage 77 - Script 10: Structured Physical State-Delta Representation (DeltaS)
Assembles the unified 4-channel physical state-delta vector:
  DeltaS = [ DeltaStructuralRelaxation, DeltaHydration, DeltaDNAResponse, DeltaFoundation ]
incorporating true physical state transitions rather than static rigid coordinates.
Outputs:
  results/stage77/STAGE77_STATE_DELTA.csv
  results/stage77/stage77_state_delta_dev.parquet
  results/stage77/stage77_state_delta_bench.parquet
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 77 - Step 10: Structured Physical State-Delta Representation ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    # 1. Load Parquets for Channels A, B, C, D
    rel_dev = pd.read_parquet("results/stage77/stage77_relaxation_dev.parquet")
    rel_bench = pd.read_parquet("results/stage77/stage77_relaxation_bench.parquet")
    
    hyd_dev = pd.read_parquet("results/stage77/stage77_hydration_dev.parquet")
    hyd_bench = pd.read_parquet("results/stage77/stage77_hydration_bench.parquet")
    
    dna_dev = pd.read_parquet("results/stage77/stage77_dna_dev.parquet")
    dna_bench = pd.read_parquet("results/stage77/stage77_dna_bench.parquet")
    
    fnd_dev = pd.read_parquet("results/stage77/stage77_foundation_dev.parquet")
    fnd_bench = pd.read_parquet("results/stage77/stage77_foundation_bench.parquet")
    
    # Baseline Stage 76 data
    s76_oof = pd.read_csv("results/stage76/STAGE76_OOF_PREDICTIONS.csv")
    s76_bench = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    dev_df = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    # 2. Assemble Development State-Delta
    print(f"  Assembling Development State-Delta (N={len(dev_df)})...")
    dev_records = []
    for i in range(len(dev_df)):
        r_rel = rel_dev.iloc[i]
        r_hyd = hyd_dev.iloc[i]
        r_dna = dna_dev.iloc[i]
        r_fnd = fnd_dev.iloc[i]
        
        y_true = dev_df.iloc[i]['y_true']
        y_s76 = s76_oof.iloc[i]['y_stage76']
        e76 = float(y_true - y_s76)
        cmpx = dev_df.iloc[i]['complex_id']
        fold = dev_df.iloc[i]['fold']
        
        # Evidence metrics
        ev_relax = r_rel['structural_relaxation_intensity']
        ev_hyd = abs(r_hyd['delta_hydration_relaxed']) + r_hyd['buried_water_estimate']
        ev_dna = r_dna['delta_dna_response']
        ev_fnd = r_fnd['foundation_shift_evidence']
        
        composite_evidence = float(np.cbrt(ev_relax * (1.0 + ev_hyd) * (1.0 + ev_dna) * (1.0 + ev_fnd)))
        
        rec = {
            "split": "development",
            "entry_idx": i,
            "complex_id": cmpx,
            "fold": fold,
            "wild_type": r_rel['wild_type'],
            "mutant": r_rel['mutant'],
            "y_true": y_true,
            "y_stage76_baseline": y_s76,
            "e_stage76": e76,
            # Channel A: Relaxation Delta
            "rmsd_relaxed_raw": r_rel['rmsd_relaxed_raw'],
            "clash_relief": r_rel['clash_relief'],
            "delta_rmsd_wt": r_rel['delta_rmsd_wt'],
            "ensemble_mean_disp": r_rel['ensemble_mean_disp'],
            "ensemble_var_disp": r_rel['ensemble_var_disp'],
            "structural_relaxation_intensity": ev_relax,
            # Channel B: Hydration Delta
            "delta_hydration_relaxed": r_hyd['delta_hydration_relaxed'],
            "hydration_relaxation_reorg": r_hyd['hydration_relaxation_reorg'],
            "delta_water_mediated_hbond": r_hyd['delta_water_mediated_hbond'],
            "buried_water_estimate": r_hyd['buried_water_estimate'],
            "hydration_energy_proxy": r_hyd['hydration_energy_proxy'],
            # Channel C: DNA Response
            "delta_dna_response": ev_dna,
            "phosphate_displacement_mean": r_dna['phosphate_displacement_mean'],
            "delta_groove_width": r_dna['delta_groove_width'],
            "delta_dna_bend_angle": r_dna['delta_dna_bend_angle'],
            # Channel D: Foundation Representation
            "delta_z_relax_norm": r_fnd['delta_z_relax_norm'],
            "cosine_sim_wt_relax": r_fnd['cosine_sim_wt_relax'],
            "foundation_shift_evidence": ev_fnd,
            "foundation_pca_0": r_fnd['foundation_pca_0'],
            "foundation_pca_1": r_fnd['foundation_pca_1'],
            # Unified Evidence
            "composite_structural_evidence": composite_evidence
        }
        dev_records.append(rec)
        
    df_state_dev = pd.DataFrame(dev_records)
    
    # 3. Assemble Benchmark State-Delta
    print(f"  Assembling Benchmark State-Delta (N={len(s76_bench)})...")
    bench_records = []
    for i in range(len(s76_bench)):
        r_rel = rel_bench.iloc[i]
        r_hyd = hyd_bench.iloc[i]
        r_dna = dna_bench.iloc[i]
        r_fnd = fnd_bench.iloc[i]
        
        y_s76 = s76_bench.iloc[i]['y_stage76']
        cmpx = s76_bench.iloc[i]['complex_id']
        
        ev_relax = r_rel['structural_relaxation_intensity']
        ev_hyd = abs(r_hyd['delta_hydration_relaxed']) + r_hyd['buried_water_estimate']
        ev_dna = r_dna['delta_dna_response']
        ev_fnd = r_fnd['foundation_shift_evidence']
        
        composite_evidence = float(np.cbrt(ev_relax * (1.0 + ev_hyd) * (1.0 + ev_dna) * (1.0 + ev_fnd)))
        
        rec = {
            "split": "benchmark",
            "entry_idx": i,
            "complex_id": cmpx,
            "fold": -1,
            "wild_type": r_rel['wild_type'],
            "mutant": r_rel['mutant'],
            "y_true": np.nan, # Isolated
            "y_stage76_baseline": y_s76,
            "e_stage76": np.nan,
            # Channel A: Relaxation Delta
            "rmsd_relaxed_raw": r_rel['rmsd_relaxed_raw'],
            "clash_relief": r_rel['clash_relief'],
            "delta_rmsd_wt": r_rel['delta_rmsd_wt'],
            "ensemble_mean_disp": r_rel['ensemble_mean_disp'],
            "ensemble_var_disp": r_rel['ensemble_var_disp'],
            "structural_relaxation_intensity": ev_relax,
            # Channel B: Hydration Delta
            "delta_hydration_relaxed": r_hyd['delta_hydration_relaxed'],
            "hydration_relaxation_reorg": r_hyd['hydration_relaxation_reorg'],
            "delta_water_mediated_hbond": r_hyd['delta_water_mediated_hbond'],
            "buried_water_estimate": r_hyd['buried_water_estimate'],
            "hydration_energy_proxy": r_hyd['hydration_energy_proxy'],
            # Channel C: DNA Response
            "delta_dna_response": ev_dna,
            "phosphate_displacement_mean": r_dna['phosphate_displacement_mean'],
            "delta_groove_width": r_dna['delta_groove_width'],
            "delta_dna_bend_angle": r_dna['delta_dna_bend_angle'],
            # Channel D: Foundation Representation
            "delta_z_relax_norm": r_fnd['delta_z_relax_norm'],
            "cosine_sim_wt_relax": r_fnd['cosine_sim_wt_relax'],
            "foundation_shift_evidence": ev_fnd,
            "foundation_pca_0": r_fnd['foundation_pca_0'],
            "foundation_pca_1": r_fnd['foundation_pca_1'],
            # Unified Evidence
            "composite_structural_evidence": composite_evidence
        }
        bench_records.append(rec)
        
    df_state_bench = pd.DataFrame(bench_records)
    
    # Save STAGE77_STATE_DELTA.csv
    df_state_all = pd.concat([df_state_dev, df_state_bench], ignore_index=True)
    out_csv = "results/stage77/STAGE77_STATE_DELTA.csv"
    df_state_all.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv} ({len(df_state_all)} rows)")
    
    # Save parquets
    dev_pq = "results/stage77/stage77_state_delta_dev.parquet"
    bench_pq = "results/stage77/stage77_state_delta_bench.parquet"
    df_state_dev.to_parquet(dev_pq, index=False)
    df_state_bench.to_parquet(bench_pq, index=False)
    print(f"  Saved {dev_pq} ({len(df_state_dev)} rows)")
    print(f"  Saved {bench_pq} ({len(df_state_bench)} rows)")

if __name__ == "__main__":
    main()

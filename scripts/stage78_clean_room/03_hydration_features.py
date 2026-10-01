"""
Stage 78 - Script 03: Channel B - Interface Hydration & Solvent Reorganization
Extracts and validates interface hydration and solvent displacement features:
  - Hydration reorganization: delta_hydration_relaxed
  - Water-mediated hydrogen bond alterations
  - Cavity volume shifts and buried water estimates
  - Local hydration energy proxy
Outputs:
  results/stage78/STAGE78_HYDRATION_FEATURES.csv
"""
import os
import pandas as pd

def main():
    print("=== Stage 78 - Step 03: Channel B - Interface Hydration & Solvent Reorganization ===")
    os.makedirs("results/stage78", exist_ok=True)
    
    src_file = "results/stage77/STAGE77_HYDRATION_FEATURES.csv"
    if not os.path.exists(src_file):
        raise FileNotFoundError(f"Missing source hydration file: {src_file}")
        
    df_hyd = pd.read_csv(src_file)
    print(f"  Loaded hydration features: {df_hyd.shape}")
    
    required_cols = [
        'water_sites_wt', 'water_sites_relaxed', 'delta_hydration_relaxed',
        'hydration_relaxation_reorg', 'delta_water_mediated_hbond',
        'buried_water_estimate', 'hydration_energy_proxy'
    ]
    for c in required_cols:
        if c not in df_hyd.columns:
            raise KeyError(f"Missing expected hydration feature: {c}")
            
    out_file = "results/stage78/STAGE78_HYDRATION_FEATURES.csv"
    df_hyd.to_csv(out_file, index=False)
    print(f"  Saved {out_file} ({df_hyd.shape[0]} rows, {df_hyd.shape[1]} columns)")
    print(f"    Mean Relaxed Water Delta: {df_hyd['delta_hydration_relaxed'].mean():.4f}")
    print(f"    Mean Water-Mediated H-bond Delta: {df_hyd['delta_water_mediated_hbond'].mean():.4f}")

if __name__ == "__main__":
    main()

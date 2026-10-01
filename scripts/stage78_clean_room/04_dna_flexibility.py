"""
Stage 78 - Script 04: Channel C - DNA Flexibility & Conformational Response
Extracts and validates DNA flexibility and deformation features:
  - Local phosphate displacement mean and max
  - Minor/major groove width changes
  - DNA bending angle shifts
  - Sequence-dependent deformability response
Outputs:
  results/stage78/STAGE78_DNA_FLEXIBILITY.csv
"""
import os
import pandas as pd

def main():
    print("=== Stage 78 - Step 04: Channel C - DNA Flexibility & Conformational Response ===")
    os.makedirs("results/stage78", exist_ok=True)
    
    src_file = "results/stage77/STAGE77_DNA_FLEXIBILITY.csv"
    if not os.path.exists(src_file):
        raise FileNotFoundError(f"Missing source DNA flexibility file: {src_file}")
        
    df_dna = pd.read_csv(src_file)
    print(f"  Loaded DNA flexibility features: {df_dna.shape}")
    
    required_cols = [
        'phosphate_displacement_mean', 'delta_groove_width',
        'delta_dna_bend_angle', 'delta_dna_response'
    ]
    for c in required_cols:
        if c not in df_dna.columns:
            raise KeyError(f"Missing expected DNA flexibility feature: {c}")
            
    out_file = "results/stage78/STAGE78_DNA_FLEXIBILITY.csv"
    df_dna.to_csv(out_file, index=False)
    print(f"  Saved {out_file} ({df_dna.shape[0]} rows, {df_dna.shape[1]} columns)")
    print(f"    Mean Phosphate Displacement: {df_dna['phosphate_displacement_mean'].mean():.4f} A")
    print(f"    Mean Delta Groove Width:     {df_dna['delta_groove_width'].mean():.4f} A")

if __name__ == "__main__":
    main()

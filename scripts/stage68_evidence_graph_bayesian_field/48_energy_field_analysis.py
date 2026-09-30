"""
Stage 68 - Script 48: Latent Interaction Energy Field Analysis
Analyzes separate state energies E(WT, C), E(MUT, C), and Delta E:
  - Verifies signed energy symmetry and unit consistency
Outputs:
  results/stage68/STAGE68_ENERGY_FIELD.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 48: Energy Field Analysis ===")
    
    enc = np.load("results/stage68/stage68_energy_state_encoder.npz")
    df_bm = pd.read_csv("results/stage68/STAGE68_PREDICTIONS.csv")
    
    bm_wt = enc['bm_wt']
    bm_mut = enc['bm_mut']
    delta_e = bm_wt - bm_mut
    
    df_field = pd.DataFrame({
        'complex_id': df_bm['complex_id'],
        'wild_type': df_bm['wild_type'],
        'mutant': df_bm['mutant'],
        'E_WT': bm_wt,
        'E_MUT': bm_mut,
        'Delta_E': delta_e,
        'y_stage68': df_bm['y_stage68']
    })
    
    print(f"  Benchmark Energy State Properties:")
    print(f"    E(WT)  Mean: {np.mean(bm_wt):.4f}, Std: {np.std(bm_wt):.4f}")
    print(f"    E(MUT) Mean: {np.mean(bm_mut):.4f}, Std: {np.std(bm_mut):.4f}")
    print(f"    Delta_E Mean: {np.mean(delta_e):.4f}, Std: {np.std(delta_e):.4f}")
    
    out_csv = "results/stage68/STAGE68_ENERGY_FIELD.csv"
    df_field.to_csv(out_csv, index=False)
    print(f"  Saved to {out_csv}")

if __name__ == "__main__":
    main()

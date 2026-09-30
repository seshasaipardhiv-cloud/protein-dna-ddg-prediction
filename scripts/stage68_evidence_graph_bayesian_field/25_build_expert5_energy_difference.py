"""
Stage 68 - Script 25: Expert 5 - WT/MUT Energy-Difference Network
Evaluates the physical signed energy difference network Delta E = E(WT, C) - E(MUT, C).
Outputs:
  results/stage68/stage68_expert5_energy_difference.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 25: Expert 5 - WT/MUT Energy Difference Network ===")
    
    state_enc = np.load("results/stage68/stage68_energy_state_encoder.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    pred_e5_oof = state_enc['pred_diff_oof']
    pred_e5_bm  = state_enc['pred_diff_bm']
    
    sse_e5 = float(np.sum((y_dev - pred_e5_oof)**2))
    r_e5 = float(np.corrcoef(y_dev, pred_e5_oof)[0, 1])
    print(f"  Expert 5 (Energy Difference) LOCO SSE: {sse_e5:.2f} (r = {r_e5:.4f})")
    
    out_path = "results/stage68/stage68_expert5_energy_difference.npz"
    np.savez_compressed(
        out_path,
        pred_e5_oof=pred_e5_oof.astype(np.float32),
        pred_e5_bm=pred_e5_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()

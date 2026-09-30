"""
Stage 69 - Script 24: Expert 2 - Invariant Risk Model (IRM)
Encapsulates the Invariant Risk Model into Expert 2.
Outputs:
  results/stage69/stage69_expert2_irm.npz
"""
import numpy as np

def main():
    print("=== Stage 69 - Step 24: Expert 2 - Invariant Risk Model ===")
    
    irm = np.load("results/stage69/stage69_irm_model.npz")
    out_path = "results/stage69/stage69_expert2_irm.npz"
    np.savez_compressed(
        out_path,
        pred_e2_oof=irm['pred_irm_oof'],
        pred_e2_bm=irm['pred_irm_bm']
    )
    print(f"  Expert 2 (IRM) ready. Saved to {out_path}")

if __name__ == "__main__":
    main()

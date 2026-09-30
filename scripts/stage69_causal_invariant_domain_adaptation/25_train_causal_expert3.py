"""
Stage 69 - Script 25: Expert 3 - GroupDRO Robust Optimization
Encapsulates the GroupDRO robust optimization model into Expert 3.
Outputs:
  results/stage69/stage69_expert3_groupdro.npz
"""
import numpy as np

def main():
    print("=== Stage 69 - Step 25: Expert 3 - GroupDRO Model ===")
    
    gdro = np.load("results/stage69/stage69_groupdro_model.npz")
    out_path = "results/stage69/stage69_expert3_groupdro.npz"
    np.savez_compressed(
        out_path,
        pred_e3_oof=gdro['pred_gdro_oof'],
        pred_e3_bm=gdro['pred_gdro_bm']
    )
    print(f"  Expert 3 (GroupDRO) ready. Saved to {out_path}")

if __name__ == "__main__":
    main()

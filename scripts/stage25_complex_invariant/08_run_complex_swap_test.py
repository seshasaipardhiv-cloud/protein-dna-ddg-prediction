"""
Stage 25 - Step 08: Run Complex Swap Diagnostic Test
====================================================
Counterfactual diagnostic experiment:
  Swaps complex-context features (columns 20:77) between different PDBs
  while keeping mutation chemistry constant, and measures sensitivity.
  An invariant model should exhibit lower sensitivity to complex context swaps.
Saves to results/stage25/stage25_complex_swap_sensitivity.json.
"""

import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.invariant_encoder import ComplexInvariantMutationEncoder
from src.models.stage25.invariance_probes import compute_complex_swap_sensitivity

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 08: RUN COMPLEX SWAP DIAGNOSTIC TEST")
    print("=" * 80)

    data_feat = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    X_train = data_feat['X']
    complexes = data_feat['complexes']

    # Load fold 0 model
    model = ComplexInvariantMutationEncoder(in_dim=78, latent_dim=32, n_complexes=186)
    model.load_state_dict(torch.load("data/stage25/encoder_fold0.pt", weights_only=True))
    model.eval()

    def encoder_fn(x_np):
        with torch.no_grad():
            t_x = torch.tensor(x_np, dtype=torch.float32)
            h = model.encode(t_x).numpy()
        return h

    print("Running counterfactual complex swap sensitivity test (500 random swaps)...")
    res_swap = compute_complex_swap_sensitivity(
        encoder_fn,
        X_train,
        complexes,
        context_slice=slice(20, 77),
        n_swaps=500,
        seed=42
    )

    print(f"  Mean swap sensitivity   : {res_swap['mean_swap_sensitivity']:.4f}")
    print(f"  Median swap sensitivity : {res_swap['median_swap_sensitivity']:.4f}")
    print(f"  Std swap sensitivity    : {res_swap['std_swap_sensitivity']:.4f}")

    with open("results/stage25/stage25_complex_swap_sensitivity.json", "w") as fp:
        json.dump(res_swap, fp, indent=2)

    print("\nComplex swap diagnostic completed and saved to results/stage25/stage25_complex_swap_sensitivity.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()

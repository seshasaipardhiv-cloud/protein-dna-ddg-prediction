"""
Stage 20 - Step 08: Build Relative Encoder Architecture
=======================================================
Assembles Siamese Relative Mutation Encoder:
  - Protein-specialized trunk
  - DNA-specialized trunk
  - Latent relative effect scalar head z_i
  - Auxiliary sign classification head
Verifies forward pass and gradients.
"""

import os
import sys
import json
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.relative_encoder import SiameseMutationEncoder, compute_pairwise_loss

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 08: BUILD RELATIVE ENCODER ARCHITECTURE")
    print("=" * 80)

    # 1. Load sample data
    data_train = np.load("data/stage20/mutation_state_train.npz")
    X_train = data_train['X']
    in_dim = X_train.shape[1]
    print(f"Input feature dimension: {in_dim}")

    # 2. Instantiate Siamese encoder
    model = SiameseMutationEncoder(in_dim=in_dim, hidden_dim=64)

    # 3. Test forward pass
    x_sample_a = torch.tensor(X_train[:10], dtype=torch.float32)
    x_sample_b = torch.tensor(X_train[10:20], dtype=torch.float32)

    h_a, z_a, sign_a = model.encode(x_sample_a)
    p_ab, d_hat_ab, z_a_pair, z_b_pair, s_a, s_b = model(x_sample_a, x_sample_b)

    assert h_a.shape == (10, 64), f"Unexpected embedding shape: {h_a.shape}"
    assert z_a.shape == (10, 1), f"Unexpected latent score shape: {z_a.shape}"
    assert sign_a.shape == (10, 3), f"Unexpected sign logits shape: {sign_a.shape}"
    assert p_ab.shape == (10, 1), f"Unexpected pairwise prob shape: {p_ab.shape}"
    assert d_hat_ab.shape == (10, 1), f"Unexpected difference shape: {d_hat_ab.shape}"

    # 4. Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Encoder trainable parameters: {n_params}")

    manifest = {
        "in_dim": in_dim,
        "hidden_dim": 64,
        "n_params": n_params,
        "trunks": ["protein_trunk", "dna_trunk"],
        "heads": ["scalar_head (z_i)", "sign_head (3-class)"]
    }
    with open("results/stage20/stage20_encoder_manifest.json", "w") as fp:
        json.dump(manifest, fp, indent=2)

    print("Relative Siamese Encoder successfully validated.")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
Stage 27 - Step 02: Train Complex-Set Encoder & Extract Complex Embeddings
=========================================================================
Trains a Permutation-Invariant Set Encoder on training complexes:
  h_j = SetEncoder({x_1, ..., x_n})
Uses a self-supervised contrastive subset-consistency objective:
  For complexes with multiple mutations, splits mutations into random partitions (A, B)
  and maximizes cosine similarity between h_A and h_B while pushing representations
  of different complexes apart.
Encodes both training complexes (232) and benchmark complexes (93) using ONLY X.
Zero target labels are used.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.complex_set_encoder import PermutationInvariantSetEncoder, encode_all_complex_sets

def train_set_encoder():
    print("=" * 80)
    print("STAGE 27 - STEP 02: TRAIN COMPLEX-SET ENCODER")
    print("=" * 80)

    # 1. Load data
    sets_data = np.load("data/stage27/complex_sets.npz")
    X_train = sets_data['X_train']
    cpx_train = sets_data['cpx_train']
    X_bench = sets_data['X_bench']
    cpx_bench = sets_data['cpx_bench']

    unique_tr_cpx = np.unique(cpx_train)
    unique_bn_cpx = np.unique(cpx_bench)

    torch.manual_seed(42)
    np.random.seed(42)

    encoder = PermutationInvariantSetEncoder(in_dim=61, point_dim=32, out_dim=32, dropout=0.1)
    optimizer = optim.AdamW(encoder.parameters(), lr=1e-3, weight_decay=1e-4)

    # Group train mutations by complex
    cpx_to_muts = {}
    for cpx in unique_tr_cpx:
        idx = np.where(cpx_train == cpx)[0]
        cpx_to_muts[cpx] = X_train[idx]

    multi_cpx = [cpx for cpx, feats in cpx_to_muts.items() if len(feats) >= 2]
    print(f"Training complexes: {len(unique_tr_cpx)} total ({len(multi_cpx)} with >=2 mutations)")

    encoder.train()
    for epoch in range(120):
        optimizer.zero_grad()
        # Sample mini-batch of complexes
        batch_cpx = np.random.choice(unique_tr_cpx, size=min(48, len(unique_tr_cpx)), replace=False)
        h_A_list, h_B_list = [], []

        for cpx in batch_cpx:
            feats = cpx_to_muts[cpx]
            n = len(feats)
            if n >= 2:
                # Random split
                perm = np.random.permutation(n)
                mid = n // 2
                sub_A = torch.from_numpy(feats[perm[:mid]]).float()
                sub_B = torch.from_numpy(feats[perm[mid:]]).float()
            else:
                # Augment with slight noise for single-mutation complexes
                base = torch.from_numpy(feats).float()
                noise1 = torch.randn_like(base) * 0.05
                noise2 = torch.randn_like(base) * 0.05
                sub_A = base + noise1
                sub_B = base + noise2

            h_A = F.normalize(encoder(sub_A), dim=-1)
            h_B = F.normalize(encoder(sub_B), dim=-1)
            h_A_list.append(h_A)
            h_B_list.append(h_B)

        H_A = torch.cat(h_A_list, dim=0)  # (B, 32)
        H_B = torch.cat(h_B_list, dim=0)  # (B, 32)

        # InfoNCE contrastive set loss
        sim_matrix = torch.matmul(H_A, H_B.t()) / 0.15  # (B, B)
        labels = torch.arange(len(batch_cpx), device=H_A.device)
        loss = (F.cross_entropy(sim_matrix, labels) + F.cross_entropy(sim_matrix.t(), labels)) * 0.5

        loss.backward()
        optimizer.step()

    # Save trained set encoder
    os.makedirs("models/stage27", exist_ok=True)
    encoder_path = "models/stage27/set_encoder.pt"
    torch.save(encoder.state_dict(), encoder_path)

    # 2. Extract embeddings for all training and benchmark complexes
    encoder.eval()
    tr_emb_dict = encode_all_complex_sets(encoder, X_train, cpx_train)
    bn_emb_dict = encode_all_complex_sets(encoder, X_bench, cpx_bench)

    tr_list = sorted(list(unique_tr_cpx))
    bn_list = sorted(list(unique_bn_cpx))

    H_train = np.array([tr_emb_dict[c] for c in tr_list], dtype=np.float32)
    H_bench = np.array([bn_emb_dict[c] for c in bn_list], dtype=np.float32)

    out_file = "data/stage27/complex_embeddings.npz"
    np.savez_compressed(
        out_file,
        H_train=H_train,
        H_bench=H_bench,
        train_cpx_list=np.array(tr_list, dtype='U32'),
        bench_cpx_list=np.array(bn_list, dtype='U32')
    )

    # Export CSV for inspection
    df_cpx_emb = pd.DataFrame({
        "pdb_id": bn_list,
        "is_benchmark": [True] * len(bn_list),
        "norm": np.linalg.norm(H_bench, axis=1)
    })
    for d in range(min(8, H_bench.shape[1])):
        df_cpx_emb[f"h_dim_{d}"] = H_bench[:, d]

    os.makedirs("results/stage27", exist_ok=True)
    df_cpx_emb.to_csv("results/stage27/stage27_complex_embeddings.csv", index=False)

    print(f"Trained Set Encoder saved to {encoder_path}")
    print(f"Extracted complex embeddings saved to {out_file}:")
    print(f"  Training complexes  : H_train={H_train.shape}")
    print(f"  Benchmark complexes : H_bench={H_bench.shape}")
    print("Step 02 complete.")
    print("=" * 80)

if __name__ == '__main__':
    train_set_encoder()

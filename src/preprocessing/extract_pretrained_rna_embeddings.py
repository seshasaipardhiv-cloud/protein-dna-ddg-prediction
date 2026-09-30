"""
Extracts frozen 64-dimensional nucleic-acid interface representations
from the pretrained RNA model for all 976 benchmark mutations.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.training.pretrain_rna_representation import (
    RNAPretrainedDifferenceEncoder, AA_TO_IDX, HYDROPATHY
)
from src.preprocessing.evolutionary_features import get_blosum62, get_grantham
from src.preprocessing.graph_builder import RES_VOLUMES, RES_FORMAL_CHARGES
from src.preprocessing.sidechain_modeler import AA_1_TO_3

def extract_pretrained_rna_embeddings():
    print("================================================================================")
    print("EXTRACTING PRETRAINED RNA REPRESENTATIONS FOR BENCHMARK")
    print("================================================================================")

    weights_path = "results/final_benchmark/pretrained_rna_graph_encoder.pt"
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    out_npy = "results/final_benchmark/pretrained_rna_benchmark_embeddings.npy"

    df = pd.read_csv(mapping_csv)
    n_total = len(df)
    print(f"Loaded {n_total} benchmark mutations from {mapping_csv}.")

    model = RNAPretrainedDifferenceEncoder(embed_dim=64, hidden_dim=128)
    ckpt = torch.load(weights_path, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    all_z_diff = []

    with torch.no_grad():
        for idx, row in df.iterrows():
            wt = row['Dataset_WT']
            mut = row['Dataset_Mutant']

            wt_idx = torch.tensor([AA_TO_IDX.get(wt, 0)], dtype=torch.long)
            mut_idx = torch.tensor([AA_TO_IDX.get(mut, 0)], dtype=torch.long)

            blosum = get_blosum62(wt, mut)
            grantham = get_grantham(wt, mut)
            d_vol = RES_VOLUMES.get(AA_1_TO_3.get(mut, 'ALA'), 100.0) - RES_VOLUMES.get(AA_1_TO_3.get(wt, 'ALA'), 100.0)
            d_chg = RES_FORMAL_CHARGES.get(AA_1_TO_3.get(mut, 'ALA'), 0.0) - RES_FORMAL_CHARGES.get(AA_1_TO_3.get(wt, 'ALA'), 0.0)
            d_hydro = HYDROPATHY.get(mut, 0.0) - HYDROPATHY.get(wt, 0.0)

            feats = torch.tensor([[
                blosum / 10.0,
                grantham / 100.0,
                d_vol / 100.0,
                d_chg,
                d_hydro / 5.0
            ]], dtype=torch.float32)

            z_diff, _, _, _, _ = model(wt_idx, mut_idx, feats)
            all_z_diff.append(z_diff.squeeze(0).numpy())

    all_z_diff = np.array(all_z_diff, dtype=np.float32)
    print(f"Pretrained RNA representation shape: {all_z_diff.shape}")

    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, all_z_diff)
    print(f"[SAVED] {out_npy}\n")

if __name__ == '__main__':
    extract_pretrained_rna_embeddings()

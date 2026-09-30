"""
Stage 24 - Step 10: Build Raw Pairwise Features
===============================================
Stores raw pairwise signals p_P and p_D for both OOF and Benchmark evaluations.
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 10: BUILD RAW PAIRWISE FEATURES")
    print("=" * 80)

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")

    p_prot_oof = data_prot['p_oof']
    p_prot_bm = data_prot['p_bm']

    p_dna_oof = data_dna['p_oof']
    p_dna_bm = data_dna['p_bm']

    np.savez_compressed(
        "data/stage24/features_raw.npz",
        p_prot_oof=p_prot_oof,
        p_prot_bm=p_prot_bm,
        p_dna_oof=p_dna_oof,
        p_dna_bm=p_dna_bm
    )

    print("Raw pairwise features saved to data/stage24/features_raw.npz")
    print("=" * 80)

if __name__ == "__main__":
    main()

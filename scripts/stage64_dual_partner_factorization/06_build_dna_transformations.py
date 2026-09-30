"""
Stage 64 - Script 06: Build DNA Transformation Features
Constructs rich DNA-mutation transformation vectors:
  - Base composition delta: WT base pair, MUT base pair, one-hot encodings
  - Transition vs transversion, purine/pyrimidine shifts, GC content change
  - DNA structural features (64 features from expert set)
  - Contacting protein environment features

Output: results/stage64/stage64_dna_transformations.npz
"""
import os
import numpy as np
import pandas as pd

def build_dna_transform(df_dna):
    n = len(df_dna)
    feats = []

    BP_MAP = {'AT': 0, 'TA': 1, 'GC': 2, 'CG': 3}
    
    for _, row in df_dna.iterrows():
        wt_bp = str(row['wild_type']).upper().strip()
        mut_bp = str(row['mutant']).upper().strip()

        # One hot base pairs (4 + 4)
        wt_oh = [float(wt_bp == k) for k in ['AT', 'TA', 'GC', 'CG']]
        mut_oh = [float(mut_bp == k) for k in ['AT', 'TA', 'GC', 'CG']]

        # Base pair properties
        wt_gc = float(wt_bp in ['GC', 'CG'])
        mut_gc = float(mut_bp in ['GC', 'CG'])
        delta_gc = mut_gc - wt_gc

        # Transition vs transversion
        # Transitions: AT <-> GC or TA <-> CG
        is_transition = float((wt_bp in ['AT', 'TA'] and mut_bp in ['GC', 'CG']) or 
                              (wt_bp in ['GC', 'CG'] and mut_bp in ['AT', 'TA']))
        
        # Purine shifts
        # A, G are purines (R); C, T are pyrimidines (Y)
        wt_purines = float((wt_bp[0] in ['A', 'G']) if len(wt_bp) > 0 else 0)
        mut_purines = float((mut_bp[0] in ['A', 'G']) if len(mut_bp) > 0 else 0)
        delta_purines = mut_purines - wt_purines

        f_base = wt_oh + mut_oh + [wt_gc, mut_gc, delta_gc, is_transition, delta_purines]
        feats.append(f_base)

    X_base = np.array(feats, dtype=np.float32)

    # Structural DNA features (dna_feat_0 to dna_feat_63)
    feat_cols = [c for c in df_dna.columns if c.startswith('dna_feat_')]
    if len(feat_cols) > 0:
        X_struct = df_dna[feat_cols].fillna(0.0).values.astype(np.float32)
    else:
        X_struct = np.zeros((n, 64), dtype=np.float32)

    # Physical environment features (temp, pH, obs count, tier)
    tier_map = {'Tier_A_Gold': 1.0, 'Tier_B_Silver': 0.5, 'Tier_C_Bronze': 0.0}
    tier_vals = df_dna['dataset_tier'].map(tier_map).fillna(0.0).values[:, None] if 'dataset_tier' in df_dna.columns else np.zeros((n, 1))

    env_cols = ['temperature_k', 'ph', 'observation_count']
    env_cols = [c for c in env_cols if c in df_dna.columns]
    if len(env_cols) > 0:
        X_num = df_dna[env_cols].fillna(0.0).values.astype(np.float32)
        X_env = np.hstack([X_num, tier_vals.astype(np.float32)])
    else:
        X_env = tier_vals.astype(np.float32)

    return X_base, X_struct, X_env

def main():
    print("=== Stage 64 - Step 06: Build DNA Transformation Features ===")
    
    dna_train = pd.read_parquet("results/stage64/stage64_dna_train.parquet")
    print(f"  DNA train: {dna_train.shape}")

    X_base_dna, X_struct_dna, X_env_dna = build_dna_transform(dna_train)
    X_dna_full = np.hstack([X_base_dna, X_struct_dna, X_env_dna])

    print(f"  DNA base features: {X_base_dna.shape[1]}")
    print(f"  DNA struct features: {X_struct_dna.shape[1]}")
    print(f"  DNA env features: {X_env_dna.shape[1]}")
    print(f"  DNA total features: {X_dna_full.shape[1]}")

    os.makedirs("results/stage64", exist_ok=True)
    np.savez_compressed(
        "results/stage64/stage64_dna_transformations.npz",
        X_base_dna=X_base_dna,
        X_struct_dna=X_struct_dna,
        X_env_dna=X_env_dna,
        X_dna_full=X_dna_full,
    )
    print("  Saved to results/stage64/stage64_dna_transformations.npz")

if __name__ == "__main__":
    main()

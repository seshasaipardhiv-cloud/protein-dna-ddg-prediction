"""
Stage 64 - Script 04: Split Protein / DNA Datasets
Creates separate clean protein and DNA training splits with aligned features.

Outputs:
  results/stage64/stage64_protein_train.parquet  (1180 rows)
  results/stage64/stage64_dna_train.parquet      (450 rows)
"""
import os, json
import numpy as np, pandas as pd

def main():
    print("=== Stage 64 - Step 04: Split Protein / DNA Datasets ===")

    registry = pd.read_csv("results/stage64/stage64_full_nonbenchmark_registry.csv")
    dev_df   = pd.read_parquet("results/stage64/stage64_aligned_dev.parquet")

    # --- PROTEIN SPLIT ---
    prot_reg = registry[registry['partner_type'] == 'protein'].reset_index(drop=True)
    print(f"  Protein mutations: {len(prot_reg)}")

    # Protein training data = dev_df (already aligned with Stage 62 OOF)
    assert len(dev_df) == len(prot_reg), f"Mismatch: dev={len(dev_df)}, prot_reg={len(prot_reg)}"
    prot_train = dev_df.copy()
    prot_train['partner_type'] = 'protein'
    prot_train['canon_key']    = prot_reg['canon_key'].values

    out_prot = "results/stage64/stage64_protein_train.parquet"
    prot_train.to_parquet(out_prot, index=False)
    print(f"  Saved protein train to {out_prot} ({prot_train.shape})")

    # --- DNA SPLIT ---
    dna_reg = registry[registry['partner_type'] == 'dna'].reset_index(drop=True)
    print(f"\n  DNA mutations: {len(dna_reg)}")

    # Load DNA-specific features
    dna_mut_feats = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")

    # Filter to non-benchmark, non-excluded DNA feats
    # Align by canon_key
    dna_feat_cols = ['canonical_mutation_key'] + \
                    [c for c in dna_mut_feats.columns if c.startswith('dna_feat')] + \
                    ['norm_wt_bp', 'norm_mut_bp', 'temperature_k', 'ph',
                     'normalized_ddg_median', 'normalized_ddg_mean',
                     'observation_count', 'dataset_tier']
    dna_feat_cols = [c for c in dna_feat_cols if c in dna_mut_feats.columns]

    dna_feats_sub = dna_mut_feats[dna_feat_cols].copy()
    dna_feats_sub = dna_feats_sub.rename(columns={'canonical_mutation_key': 'canon_key'})

    # Stage34 DNA training targets
    all_mut = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    dna_only = all_mut[all_mut['is_dna']].reset_index(drop=True)
    print(f"  Stage34 DNA rows: {len(dna_only)}")

    # Load stage12 DNA expert features (train set = 850 rows, includes both protein and DNA)
    exp_dna_tr = pd.read_parquet("data/stage12/features/expert_dna_train.parquet")
    dna_stage12_feats = exp_dna_tr[[c for c in exp_dna_tr.columns if c.startswith('dna_')]].copy()
    # The stage12 train features have 850 rows - first 400 are DNA, rest are protein hybrid
    # Use only the DNA-mutation rows from stage34 and align

    # Build DNA training dataframe
    dna_train = dna_only.copy()
    dna_train.columns = ['canon_key','pdb_id','chain','residue_position',
                          'wild_type','mutant','is_dna','mutation_class','target','fold']
    dna_train['partner_type'] = 'dna'

    # Merge DNA structural features
    dna_train = dna_train.merge(dna_feats_sub, on='canon_key', how='left')

    # Fill missing features with 0 (some DNA mutations may not have all features)
    feat_cols = [c for c in dna_train.columns if c.startswith('dna_feat')]
    dna_train[feat_cols] = dna_train[feat_cols].fillna(0.0)

    # Add base-type features from wild_type/mutant
    # DNA wild_type: AT, GC, etc.; mutant: CG, TA, etc.
    BASES = {'A': 0, 'T': 1, 'G': 2, 'C': 3}
    def encode_bp(bp_str):
        if isinstance(bp_str, str) and len(bp_str) == 2:
            b1 = BASES.get(bp_str[0], -1)
            b2 = BASES.get(bp_str[1], -1)
            return b1, b2
        return -1, -1

    wt_b1, wt_b2 = zip(*dna_train['wild_type'].apply(encode_bp))
    mut_b1, mut_b2 = zip(*dna_train['mutant'].apply(encode_bp))
    dna_train['wt_base1'] = wt_b1
    dna_train['wt_base2'] = wt_b2
    dna_train['mut_base1'] = mut_b1
    dna_train['mut_base2'] = mut_b2
    dna_train['wt_is_gc'] = dna_train['wild_type'].isin(['GC', 'CG']).astype(float)
    dna_train['mut_is_gc'] = dna_train['mutant'].isin(['GC', 'CG']).astype(float)
    dna_train['delta_gc']  = dna_train['mut_is_gc'] - dna_train['wt_is_gc']
    dna_train['is_transition'] = (
        dna_train['wild_type'].isin(['AT','GC']) & dna_train['mutant'].isin(['CG','TA'])
        | dna_train['wild_type'].isin(['GC','CG']) & dna_train['mutant'].isin(['AT','TA'])
    ).astype(float)

    out_dna = "results/stage64/stage64_dna_train.parquet"
    dna_train.to_parquet(out_dna, index=False)
    print(f"  Saved DNA train to {out_dna} ({dna_train.shape})")
    print(f"  DNA train folds: {sorted(dna_train['fold'].unique())}")
    print(f"  DNA target stats: mean={dna_train['target'].mean():.4f}, std={dna_train['target'].std():.4f}")

if __name__ == "__main__":
    main()

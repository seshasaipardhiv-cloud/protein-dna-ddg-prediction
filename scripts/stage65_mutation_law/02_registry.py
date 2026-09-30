"""
Stage 65 - Script 02: Full Non-Benchmark Registry & Baseline Alignment
Loads all 1630 non-benchmark mutations (1180 protein + 450 DNA).
Aligns Stage 64 OOF predictions on the development pool:
  e_64 = y_true - y_stage64_oof

Outputs:
  results/stage65/stage65_full_registry.csv
  results/stage65/stage65_aligned_dev.parquet
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 02: Full Registry & Baseline Alignment ===")
    os.makedirs("results/stage65", exist_ok=True)

    # Load Stage 64 full non-benchmark registry
    reg_path = "results/stage64/stage64_full_nonbenchmark_registry.csv"
    assert os.path.exists(reg_path), f"Missing {reg_path}"
    registry = pd.read_csv(reg_path)

    # Exclusions
    excl = pd.read_csv("data/expanded/excluded_benchmark_overlap.csv")
    excl_keys = set(excl['canon_key'].tolist())
    assert len(set(registry['canon_key']).intersection(excl_keys)) == 0, "Benchmark overlap in registry!"

    # Load Stage 64 OOF predictions for the 1180 protein mutations
    s64_oof_path = "results/stage64/stage64_fallback_policy.csv"
    assert os.path.exists(s64_oof_path), f"Missing {s64_oof_path}"
    df_s64_oof = pd.read_csv(s64_oof_path)

    # Load PDA features for protein
    pda_tr = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")

    # Build aligned protein dev set
    prot_mask = (registry['partner_type'] == 'protein')
    prot_reg  = registry[prot_mask].reset_index(drop=True)

    dev_aligned = df_s64_oof[['canon_key', 'complex_id', 'fold', 'y_true', 'y_s62', 'y_final_oof']].copy()
    dev_aligned = dev_aligned.rename(columns={'y_s62': 'y_stage62_oof', 'y_final_oof': 'y_stage64_oof'})
    dev_aligned['e_64'] = dev_aligned['y_true'] - dev_aligned['y_stage64_oof']
    dev_aligned['wild_type'] = prot_reg['wild_type'].values
    dev_aligned['mutant']    = prot_reg['mutant'].values
    dev_aligned['partner_type'] = 'protein'

    for col in pda_tr.columns:
        if col not in dev_aligned.columns:
            dev_aligned[col] = pda_tr[col].values

    sse_64_oof = float(np.sum(dev_aligned['e_64']**2))
    print(f"  Total non-benchmark registry mutations: {len(registry)} "
          f"(protein={int((registry['partner_type']=='protein').sum())}, DNA={int((registry['partner_type']=='dna').sum())})")
    print(f"  Stage 64 Dev OOF SSE: {sse_64_oof:.4f}")
    print(f"  e_64 mean={dev_aligned['e_64'].mean():.4f}, std={dev_aligned['e_64'].std():.4f}")

    # Save
    out_reg = "results/stage65/stage65_full_registry.csv"
    registry.to_csv(out_reg, index=False)

    out_dev = "results/stage65/stage65_aligned_dev.parquet"
    dev_aligned.to_parquet(out_dev, index=False)

    print(f"  Saved registry to {out_reg}")
    print(f"  Saved aligned dev set to {out_dev} ({dev_aligned.shape})")

if __name__ == "__main__":
    main()

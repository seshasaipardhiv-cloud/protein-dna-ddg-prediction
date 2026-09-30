"""
Stage 65 - Script 06: Build DNA Local Environment Equation
Constructs the structural DNA environment representations for the 450 DNA experimental mutations
and aligns cross-partner interface descriptors.

Outputs: results/stage65/stage65_dna_environment.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 65 - Step 06: Build DNA Local Environment ===")

    dna_tr_path = "results/stage64/stage64_dna_train.parquet"
    assert os.path.exists(dna_tr_path), f"Missing {dna_tr_path}"
    dna_df = pd.read_parquet(dna_tr_path)

    # 64 structural DNA features + base context
    feat_cols = [c for c in dna_df.columns if c.startswith('dna_feat_')]
    X_dna_geom = dna_df[feat_cols].fillna(0.0).values.astype(np.float32)

    # Environmental physical variables (temp, pH)
    env_cols = ['temperature_k', 'ph', 'observation_count']
    avail_env = [c for c in env_cols if c in dna_df.columns]
    X_dna_phys = dna_df[avail_env].fillna(0.0).values.astype(np.float32) if len(avail_env) > 0 else np.zeros((len(dna_df), 3), dtype=np.float32)

    E_dna_all = np.hstack([X_dna_geom, X_dna_phys])

    scaler = StandardScaler()
    E_dna_scaled = scaler.fit_transform(E_dna_all)

    print(f"  DNA mutations: {len(dna_df)}")
    print(f"  DNA environment features: {E_dna_scaled.shape[1]} (geom={X_dna_geom.shape[1]}, phys={X_dna_phys.shape[1]})")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_dna_environment.npz",
        E_dna_scaled=E_dna_scaled,
        E_dna_raw=E_dna_all,
        target_dna=dna_df['target'].values,
        fold_dna=dna_df['fold'].values
    )
    print("  Saved DNA environment to results/stage65/stage65_dna_environment.npz")

if __name__ == "__main__":
    main()

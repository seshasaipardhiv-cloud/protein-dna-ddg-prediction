"""
Stage 65 - Script 07: Directional Interface Transformations
Calculates explicit directional transformations between WT and MUT states:
  Delta E = E_MUT - E_WT
  Directional vector: E_WT -> E_MUT
Captures physical perturbations in SASA, electrostatics, H-bonds, packing, and contacts.

Outputs: results/stage65/stage65_interface_transformations.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def extract_delta_features(df):
    delta_cols = [
        'delta_sasa', 'delta_volume', 'delta_hydropathy', 'delta_charge',
        'delta_polarity', 'delta_aromatic', 'delta_hb_sidechain',
        'delta_interface_contacts', 'delta_vdw_energy', 'delta_elec_energy',
        'delta_donors', 'delta_acceptors', 'delta_severe_clashes',
        'hb_lost', 'hb_gained', 'is_hb_disrupted', 'unfolding_proxy'
    ]
    avail = [c for c in delta_cols if c in df.columns]
    X_delta = df[avail].fillna(0.0).values.astype(np.float32)

    # Directional vector products and interaction terms
    if 'delta_charge' in df.columns and 'delta_hydropathy' in df.columns:
        cross_term = (df['delta_charge'] * df['delta_hydropathy']).values[:, None]
        X_delta = np.hstack([X_delta, cross_term])

    return X_delta, avail

def main():
    print("=== Stage 65 - Step 07: Directional Interface Transformations ===")

    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    bench_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

    X_delta_tr, cols = extract_delta_features(dev_df)
    X_delta_b, _     = extract_delta_features(bench_pda)

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_delta_tr)
    X_b_scaled  = scaler.transform(X_delta_b)

    print(f"  Delta transformation features: {X_tr_scaled.shape[1]}")
    print(f"  Available delta descriptors: {cols}")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_interface_transformations.npz",
        Delta_E_tr=X_tr_scaled,
        Delta_E_b=X_b_scaled,
        delta_cols=np.array(cols)
    )
    print("  Saved interface transformations to results/stage65/stage65_interface_transformations.npz")

if __name__ == "__main__":
    main()

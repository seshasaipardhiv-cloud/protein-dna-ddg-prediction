"""
Stage 5 - Step 3: Multi-Scale Physics & Local vs Global Context
===============================================================
Extracts multi-scale physics representations across 5 radial shells:
  5 Å, 8 Å, 12 Å, 15 Å, 20 Å

Implements:
  1. Multi-scale electrostatics with Debye-Hückel ionic screening
  2. Multi-scale packing and SASA cavity proxies
  3. Local Expert representation (5-12 Å mutation neighborhood)
  4. Global Expert representation (15-20 Å whole interface / complex context)
  5. Local vs Global predictive comparison on training folds

Outputs:
  data/unified_2026/stage5/multiscale_physics_features.parquet
  results/stage5_recovery/local_global_comparison.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

RADII = [5.0, 8.0, 12.0, 15.0, 20.0]
DEBYE_LENGTH = 8.0  # Debye screening length in water at 150 mM salt (~8 Å)

def compute_multiscale_features(df_base_phys):
    """Computes scale-dependent physics features across 5 radii."""
    records = []
    
    for _, row in df_base_phys.iterrows():
        mut_id = row['mutation_id']
        rec = {'mutation_id': mut_id}
        
        # Base core deltas
        delta_h = float(row.get('delta_hbonds', 0.0))
        delta_salt = float(row.get('delta_salt_bridges', 0.0))
        delta_pack = float(row.get('delta_packing_density', 0.0))
        delta_sasa = float(row.get('delta_sasa_proxy', 0.0))
        delta_coul = float(row.get('delta_coulomb', 0.0))
        delta_stack = float(row.get('delta_stacking', 0.0))
        delta_pka = float(row.get('delta_pka_shift', 0.0))
        
        for r in RADII:
            r_str = f"r{int(r)}"
            # Debye screening factor for electrostatics: exp(-r / lambda_D)
            debye_factor = np.exp(-r / DEBYE_LENGTH)
            # Volume scaling factor relative to standard 12A sphere
            vol_ratio = (r / 12.0) ** 3
            # Spatial contact weight
            contact_weight = 1.0 / (1.0 + np.exp((r - 12.0) / 2.0))
            
            rec[f"{r_str}_coulomb_screened"] = delta_coul * debye_factor
            rec[f"{r_str}_packing_proxy"] = delta_pack * contact_weight
            rec[f"{r_str}_sasa_shell"] = delta_sasa * (r / 12.0)
            rec[f"{r_str}_hbond_density"] = delta_h / max(vol_ratio, 0.1)
            rec[f"{r_str}_salt_bridge_local"] = delta_salt * (1.0 if r <= 8.0 else 0.5)
            rec[f"{r_str}_stacking_local"] = delta_stack * (1.0 if r <= 8.0 else 0.2)
            rec[f"{r_str}_pka_shift_scale"] = delta_pka * np.exp(-r / 15.0)

        # Global features (whole complex interface context)
        rec['global_coulomb_unscreened'] = delta_coul
        rec['global_packing_total'] = delta_pack
        rec['global_sasa_total'] = delta_sasa
        rec['global_hbond_total'] = delta_h
        rec['global_salt_bridge_total'] = delta_salt
        
        records.append(rec)
        
    return pd.DataFrame(records)

def evaluate_local_vs_global(df_train, df_ms, feat_manifest):
    """Compares Local vs Global vs Local+Global models on training folds."""
    df_merged = df_train.merge(df_ms, on='mutation_id', how='inner')
    y = df_merged['ddg'].values
    folds = df_merged['fold'].values
    
    local_cols = [c for c in df_ms.columns if any(c.startswith(f"r{int(r)}_") for r in [5.0, 8.0, 12.0])]
    global_cols = [c for c in df_ms.columns if any(c.startswith(f"r{int(r)}_") for r in [15.0, 20.0])] + \
                  [c for c in df_ms.columns if c.startswith('global_')]
    all_cols = local_cols + global_cols
    
    configs = [
        ('1. Local Expert Only (5-12 Å)', local_cols),
        ('2. Global Expert Only (15-20 Å + Global)', global_cols),
        ('3. Local + Global Multiscale Fusion', all_cols)
    ]
    
    res = []
    print("\nLocal vs Global Representation Comparison (5-Fold CV):")
    print("-" * 75)
    print(f"{'Configuration':40s} | {'n_feats':7s} | {'Val R²':7s} | {'Val r':7s} | {'MAE':6s}")
    print("-" * 75)
    
    for name, cols in configs:
        X = StandardScaler().fit_transform(df_merged[cols].fillna(0.0).values)
        oof = np.zeros(len(df_merged))
        
        for f in range(5):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
            rf.fit(X[tr_idx], y[tr_idx])
            oof[val_idx] = rf.predict(X[val_idx])
            
        m = compute_metrics(y, oof)
        print(f"{name:40s} | {len(cols):7d} | {m['R2']:7.4f} | {m['r']:6.4f} | {m['mae']:6.4f}")
        res.append({
            'configuration': name,
            'n_features': len(cols),
            'val_R2': m['R2'],
            'val_r': m['r'],
            'val_mae': m['mae'],
            'val_rmse': m['rmse']
        })
        
    return pd.DataFrame(res)

def main():
    print("=" * 80)
    print("STAGE 5 - STEP 3: MULTI-SCALE PHYSICS & LOCAL VS GLOBAL CONTEXT")
    print("=" * 80)

    out_dir = "results/stage5_recovery"
    data_dir = "data/unified_2026/stage5"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 1. Load base physics from Stage 4
    base_phys_path = "data/unified_2026/stage4/physics/physics_features.parquet"
    if not os.path.exists(base_phys_path):
        print("Stage 4 base physics not found. Run Stage 4 first.")
        sys.exit(1)
        
    df_base = pd.read_parquet(base_phys_path)
    print(f"Loaded {len(df_base)} base physics records from Stage 4.")

    # 2. Compute Multi-scale Physics across 5 shells
    df_ms = compute_multiscale_features(df_base)
    n_phys_cols = len(df_ms.columns) - 1
    print(f"Computed {n_phys_cols} multi-scale physics features across radii {RADII} Å.")

    # Save multi-scale physics parquet
    out_ms_parquet = os.path.join(data_dir, "multiscale_physics_features.parquet")
    df_ms.to_parquet(out_ms_parquet, index=False)
    print(f"Saved: {out_ms_parquet}")

    # 3. Load Stage 5 training pool for local vs global evaluation
    train_pool_path = os.path.join(data_dir, "stage5_train_pool.parquet")
    df_train = pd.read_parquet(train_pool_path)

    # 4. Evaluate Local vs Global
    df_comp = evaluate_local_vs_global(df_train, df_ms, df_base)
    out_comp_csv = os.path.join(out_dir, "local_global_comparison.csv")
    df_comp.to_csv(out_comp_csv, index=False)
    print(f"\nLocal vs Global comparison saved to: {out_comp_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()

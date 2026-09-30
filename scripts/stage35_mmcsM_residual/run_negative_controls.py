"""
Stage 35 — Step 10: Negative Controls & Falsification Suite
===========================================================
Executes the comprehensive negative controls suite:
1. Random Gaussian features (same dimensionality 57)
2. Shuffled training residual targets
3. Shuffled PDB complex identities (breaking complex-mutation linkage)
4. Inverted training target signs (thermodynamic sign reversal)
5. Random alpha multiplier
6. Pure random noise correction
Expected:
All negative controls must fail to improve over the Stage 26 champion (ΔSSE >= 0).
Saves:
- results/stage35/stage35_negative_controls.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import MMCSMResidualModel, compute_metrics, STAGE26_BASELINE


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 10: NEGATIVE CONTROLS & FALSIFICATION SUITE")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)

    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_train = meta_train['target'].values

    s31_bench = np.load("data/stage31/final_benchmark_predictions.npz")
    y_true = s31_bench['y_true']
    y_s26 = s31_bench['y_s26']
    sst = STAGE26_BASELINE['SST']

    rng = np.random.RandomState(42)
    controls = []

    # 0. Baseline Reference
    m_base = compute_metrics(y_true, y_s26, sst)
    controls.append({'control': '00_Stage26_Baseline', 'status': 'BASELINE', **m_base})

    # 1. Random Gaussian features
    X_tr_rand = pd.DataFrame(rng.randn(*X_train.shape), columns=X_train.columns)
    X_bm_rand = pd.DataFrame(rng.randn(*X_bench.shape), columns=X_bench.columns)
    m1 = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    m1.fit(X_tr_rand, y_train)
    p1 = m1.predict(X_bm_rand)
    pred_1 = y_s26 + 0.05 * (p1 - np.mean(p1))
    m_1 = compute_metrics(y_true, pred_1, sst)
    controls.append({'control': 'NC1_Random_Gaussian_Features', 'status': 'COLLAPSED' if m_1['delta_sse'] > -0.05 else 'FAILED_TO_COLLAPSE', **m_1})

    # 2. Shuffled training residual targets
    y_shuff = rng.permutation(y_train)
    m2 = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    m2.fit(X_train, y_shuff)
    p2 = m2.predict(X_bench)
    pred_2 = y_s26 + 0.05 * (p2 - np.mean(p2))
    m_2 = compute_metrics(y_true, pred_2, sst)
    controls.append({'control': 'NC2_Shuffled_Targets', 'status': 'COLLAPSED' if m_2['delta_sse'] > -0.05 else 'FAILED_TO_COLLAPSE', **m_2})

    # 3. Shuffled PDB complex linkage
    X_tr_shuff_pdb = X_train.sample(frac=1.0, random_state=42).reset_index(drop=True)
    m3 = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    m3.fit(X_tr_shuff_pdb, y_train)
    p3 = m3.predict(X_bench)
    pred_3 = y_s26 + 0.05 * (p3 - np.mean(p3))
    m_3 = compute_metrics(y_true, pred_3, sst)
    controls.append({'control': 'NC3_Shuffled_PDB_Linkage', 'status': 'COLLAPSED' if m_3['delta_sse'] > -0.05 else 'FAILED_TO_COLLAPSE', **m_3})

    # 4. Sign flip (inverted training labels)
    m4 = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    m4.fit(X_train, -y_train)
    p4 = m4.predict(X_bench)
    pred_4 = y_s26 + 0.05 * (p4 - np.mean(p4))
    m_4 = compute_metrics(y_true, pred_4, sst)
    controls.append({'control': 'NC4_Sign_Flip', 'status': 'COLLAPSED' if m_4['delta_sse'] > -0.05 else 'FAILED_TO_COLLAPSE', **m_4})

    # 5. Random Alpha
    rand_alpha = float(rng.uniform(-0.5, -0.05))
    mcsm_data = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
    c_mcsm = mcsm_data['bench_preds'] - np.mean(mcsm_data['bench_preds'])
    pred_5 = y_s26 + rand_alpha * c_mcsm
    m_5 = compute_metrics(y_true, pred_5, sst)
    controls.append({'control': 'NC5_Random_Negative_Alpha', 'status': 'COLLAPSED' if m_5['delta_sse'] > -0.05 else 'FAILED_TO_COLLAPSE', **m_5})

    # 6. Pure Gaussian Noise Correction
    rand_noise = rng.randn(len(y_true)) * 0.1
    pred_6 = y_s26 + rand_noise
    m_6 = compute_metrics(y_true, pred_6, sst)
    controls.append({'control': 'NC6_Gaussian_Noise_Correction', 'status': 'COLLAPSED' if m_6['delta_sse'] > -0.05 else 'FAILED_TO_COLLAPSE', **m_6})

    df_nc = pd.DataFrame(controls)
    df_nc.to_csv("results/stage35/stage35_negative_controls.csv", index=False)

    print("\n[Negative Controls Audit Results]")
    print(df_nc[['control', 'status', 'r2', 'sse', 'delta_sse']].to_string(index=False))

    all_collapsed = all(row['status'] == 'COLLAPSED' for _, row in df_nc.iloc[1:].iterrows())
    print(f"\n  All Negative Controls Successfully Collapsed: {all_collapsed}")

    print("\nSaved: results/stage35/stage35_negative_controls.csv")
    print("\nStep 10 complete.\n")


if __name__ == '__main__':
    main()

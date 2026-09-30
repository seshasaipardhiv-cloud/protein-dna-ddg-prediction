"""
Stage 40 — Step 02: Build Strict Stage 36 OOF Residuals & Feature Matrices
==========================================================================
Reconstructs exact Stage 36 OOF predictions using frozen deliverable parameters
(alpha_A=0.02, alpha_B=0.01, clip_bound=1.0) and constructs feature matrices
for nested training and zero-shot benchmark evaluation.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage36 import fuse_stage36_predictions
from src.models.stage40 import PRIMARY_FEATURE_COLS


def build_oof_residuals_and_features():
    print("=" * 70)
    print("STAGE 40 — STEP 02: BUILD STRICT OOF RESIDUALS & FEATURES")
    print("=" * 70)

    # 1. Load Stage 36 OOF data
    oof_data = np.load(ROOT / "data/stage36/stage36_oof_residuals.npz", allow_pickle=True)
    y_true_oof = oof_data['y_true'].astype(np.float64)
    y_s35_oof = oof_data['y_s35_oof'].astype(np.float64)
    folds = oof_data['folds']
    complex_ids_oof = oof_data['complex_ids']
    mutation_ids_oof = oof_data['mutation_ids']

    # 2. Load Channel Predictions
    chA = np.load(ROOT / "data/stage36/channel_a_preds.npz")
    chB = np.load(ROOT / "data/stage36/channel_b_preds.npz")
    p_A_oof = chA['p_A_oof'].astype(np.float64)
    p_B_oof = chB['p_B_oof'].astype(np.float64)
    p_A_bm = chA['p_A_bench'].astype(np.float64)
    p_B_bm = chB['p_B_bench'].astype(np.float64)

    # 3. Fuse Stage 36 OOF predictions using exact frozen deliverable coefficients
    y_s36_oof = fuse_stage36_predictions(
        y_stage35=y_s35_oof,
        p_A=p_A_oof,
        p_B=p_B_oof,
        alpha_A=0.02,
        alpha_B=0.01,
        clip_bound=1.0,
        center_residuals=True,
    )
    r36_oof = y_true_oof - y_s36_oof

    # 4. Load MCSM features
    mcsm_tr = pd.read_parquet(ROOT / "data/stage34/mcsm_features_train.parquet")
    mcsm_bm = pd.read_parquet(ROOT / "data/stage34/mcsm_features_bench.parquet")

    def assemble_features(df_mcsm: pd.DataFrame, p_A_vec: np.ndarray) -> np.ndarray:
        s_A = p_A_vec
        abs_s_A = np.abs(p_A_vec)
        sub_cols = [
            'graph_norm_5A', 'graph_norm_10A', 'graph_grad_5_10',
            'rin_degree', 'rin_closeness', 'blosum62_score',
            'delta_hydropathy', 'delta_volume', 'delta_charge', 'is_dna'
        ]
        feats = [s_A.reshape(-1, 1), abs_s_A.reshape(-1, 1)]
        for col in sub_cols:
            vals = df_mcsm[col].values.astype(np.float64).reshape(-1, 1)
            feats.append(vals)
        return np.hstack(feats)

    X_train = assemble_features(mcsm_tr, p_A_oof)
    X_bench = assemble_features(mcsm_bm, p_A_bm)

    print(f"  Training samples: N={len(y_true_oof)}, Folds={len(np.unique(folds))}, Features={X_train.shape[1]}")
    print(f"  Benchmark samples: N={len(X_bench)}, Features={X_bench.shape[1]}")
    print(f"  r36 OOF mean: {np.mean(r36_oof):.4f}, std: {np.std(r36_oof):.4f}, SSE: {np.sum(r36_oof**2):.4f}")

    out_file = ROOT / "results/stage40/stage40_oof_residuals.npz"
    np.savez_compressed(
        out_file,
        y_true_oof=y_true_oof,
        y_s36_oof=y_s36_oof,
        r36_oof=r36_oof,
        folds=folds,
        complex_ids_oof=complex_ids_oof,
        mutation_ids_oof=mutation_ids_oof,
        X_train=X_train,
        X_bench=X_bench,
        p_A_oof=p_A_oof,
        p_A_bm=p_A_bm,
    )
    print(f"  Saved: {out_file}\n" + "=" * 70)
    return {
        'y_true_oof': y_true_oof,
        'y_s36_oof': y_s36_oof,
        'r36_oof': r36_oof,
        'folds': folds,
        'complex_ids_oof': complex_ids_oof,
        'mutation_ids_oof': mutation_ids_oof,
        'X_train': X_train,
        'X_bench': X_bench,
        'p_A_oof': p_A_oof,
        'p_A_bm': p_A_bm,
    }


if __name__ == "__main__":
    build_oof_residuals_and_features()

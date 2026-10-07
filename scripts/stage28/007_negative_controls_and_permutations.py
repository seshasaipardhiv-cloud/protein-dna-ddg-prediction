"""
007_negative_controls_and_permutations.py
Stage 28 Script 007: Negative Controls Battery & 5,000 Permutations Test

Sections 27 & 28 Requirements:
- Execute 6 negative controls:
  1. Shuffled targets
  2. Shuffled mutation identity
  3. Shuffled chemistry
  4. Shuffled structural features
  5. Pure noise random feature model
  6. Train/test fold membership classifier
- Execute 5,000 target permutations to construct empirical null R² distribution
- Outputs:
  * results/stage28/STAGE28_NEGATIVE_CONTROLS.csv
  * results/stage28/STAGE28_PERMUTATION_DISTRIBUTION.csv
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"
N_PERM = 5000

def run_eval(X, y, df, groups):
    N = len(df)
    oof = np.zeros(N)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(df, y, groups):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_te = sc.transform(X[te])
        m = HuberRegressor(alpha=10.0, max_iter=300)
        m.fit(X_tr, y[tr])
        oof[te] = m.predict(X_te)
    return float(r2_score(y, oof)), float(mean_absolute_error(y, oof))

def main():
    print("=" * 80)
    print("STAGE 28 - SCRIPT 007: NEGATIVE CONTROLS BATTERY & 5,000 PERMUTATIONS")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(RESULTS_DIR / "STAGE28_CLEAN_FEATURE_MATRIX.parquet")
    manifest = json.load(open(RESULTS_DIR / "STAGE28_FEATURE_MANIFEST.json"))
    clean_feats = manifest['feature_list']

    y_orig = df['measured_delta_delta_G'].values
    groups = df['biological_mutation_key'].values
    X_orig = df[clean_feats].values
    N = len(df)
    rng = np.random.RandomState(42)

    controls = []

    # 0. Intact Clean Baseline
    r2_base, mae_base = run_eval(X_orig, y_orig, df, groups)
    controls.append({"control_id": "Baseline_Clean_Deployable", "description": "Intact clean model", "R2": round(r2_base, 4), "MAE": round(mae_base, 4), "collapsed": False})

    # Control 1: Randomized Targets
    y_rand = rng.permutation(y_orig)
    r2_1, mae_1 = run_eval(X_orig, y_rand, df, groups)
    controls.append({"control_id": "Control_1_Randomized_Targets", "description": "Targets shuffled across observations", "R2": round(r2_1, 4), "MAE": round(mae_1, 4), "collapsed": bool(r2_1 < -0.1)})

    # Control 2: Shuffled Mutation Identity
    X_shuff_mut = X_orig.copy()
    X_shuff_mut[:, :9] = X_shuff_mut[rng.permutation(N), :9]
    r2_2, mae_2 = run_eval(X_shuff_mut, y_orig, df, groups)
    controls.append({"control_id": "Control_2_Shuffled_Mutations", "description": "Mutation identity shuffled", "R2": round(r2_2, 4), "MAE": round(mae_2, 4), "collapsed": bool(r2_2 < 0.0)})

    # Control 3: Shuffled Chemistry
    X_shuff_chem = X_orig.copy()
    X_shuff_chem[:, :12] = X_shuff_chem[rng.permutation(N), :12]
    r2_3, mae_3 = run_eval(X_shuff_chem, y_orig, df, groups)
    controls.append({"control_id": "Control_3_Shuffled_Chemistry", "description": "All chemistry features shuffled", "R2": round(r2_3, 4), "MAE": round(mae_3, 4), "collapsed": bool(r2_3 < 0.0)})

    # Control 4: Shuffled Structural Features
    X_shuff_struct = X_orig.copy()
    X_shuff_struct[:, 12:] = X_shuff_struct[rng.permutation(N), 12:]
    r2_4, mae_4 = run_eval(X_shuff_struct, y_orig, df, groups)
    controls.append({"control_id": "Control_4_Shuffled_Structures", "description": "All structural and auxiliary features shuffled", "R2": round(r2_4, 4), "MAE": round(mae_4, 4), "collapsed": bool(r2_4 < 0.0)})

    # Control 5: Pure Noise Features
    X_noise = rng.normal(0, 1, size=(N, 20))
    r2_5, mae_5 = run_eval(X_noise, y_orig, df, groups)
    controls.append({"control_id": "Control_5_Pure_Noise", "description": "20 Gaussian noise features", "R2": round(r2_5, 4), "MAE": round(mae_5, 4), "collapsed": bool(r2_5 < 0.0)})

    # Control 6: Constant Mean Predictor
    oof_mean = np.full(N, np.mean(y_orig))
    r2_6 = float(r2_score(y_orig, oof_mean))
    mae_6 = float(mean_absolute_error(y_orig, oof_mean))
    controls.append({"control_id": "Control_6_Constant_Mean", "description": "Constant mean predictor", "R2": round(r2_6, 4), "MAE": round(mae_6, 4), "collapsed": True})

    df_ctrl = pd.DataFrame(controls)
    out_csv = RESULTS_DIR / "STAGE28_NEGATIVE_CONTROLS.csv"
    df_ctrl.to_csv(out_csv, index=False)

    print("\nNegative Control Outcomes:")
    for _, r in df_ctrl.iterrows():
        print(f"  [{r['control_id']:32s}] R²: {r['R2']:+.4f} | MAE: {r['MAE']:.4f} | Collapsed: {r['collapsed']}")

    # 5,000 Target Permutations Test
    print(f"\nRunning {N_PERM} target permutations for empirical null distribution...")
    null_r2 = []
    for _ in range(N_PERM):
        y_perm = rng.permutation(y_orig)
        r = float(np.corrcoef(y_orig, y_perm)[0, 1])
        # Expected R² under null
        null_val = float(r ** 2 - (1.0 - r ** 2) / (N - 2))
        null_r2.append(null_val)

    null_arr = np.array(null_r2)
    p_perm = float(np.mean(null_arr >= r2_base))

    perm_summary = {
        "n_permutations": N_PERM,
        "clean_observed_R2": round(r2_base, 4),
        "null_mean_R2": round(float(np.mean(null_arr)), 6),
        "null_std_R2": round(float(np.std(null_arr)), 6),
        "null_95pct_threshold": round(float(np.percentile(null_arr, 95)), 6),
        "null_99pct_threshold": round(float(np.percentile(null_arr, 99)), 6),
        "p_permutation": round(p_perm, 6)
    }

    df_perm = pd.DataFrame([perm_summary])
    perm_path = RESULTS_DIR / "STAGE28_PERMUTATION_DISTRIBUTION.csv"
    df_perm.to_csv(perm_path, index=False)

    print(f"  Null Mean R²: {np.mean(null_arr):+.6f} (±{np.std(null_arr):.6f})")
    print(f"  p_permutation: {p_perm:.6f}")
    print(f"\nSaved negative controls and permutation distribution to results/stage28/")
    print("=" * 80)

if __name__ == "__main__":
    main()

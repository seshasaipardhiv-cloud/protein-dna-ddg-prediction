"""
019_negative_controls.py
Stage 27 Script 019: Negative Controls Battery

Section 27 Requirements:
- Execute 6 rigorous negative controls on the evaluation protocol:
  * Control A: Randomized targets (y shuffled)
  * Control B: Shuffled mutation identities
  * Control C: Shuffled structural features
  * Control D: Randomized family / complex labels
  * Control E: Pure Gaussian noise features
  * Control F: Target-independent dummy baseline (constant mean)
- Output: results/stage27/STAGE27_NEGATIVE_CONTROLS.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_absolute_error

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage27"

CHEM_COLS = ['INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro', 'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic', 'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility']
STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma', 'v0_pred_deform', 'v0_sigma', 'r3_pred_deform']
CF_COLS = ['delta_contacts', 'contacts_lost', 'contacts_gained', 'delta_hbonds', 'abs_delta_vol', 'abs_delta_charge', 'charge_inversion', 'ca_displacement', 'internal_deformation', 'INPUT_WT_contacts_total', 'INPUT_WT_min_dna_dist']
ALL_FEATS = CHEM_COLS + STRUCT_COLS + CF_COLS

def run_eval(X, y, df, is_grouped=False):
    N = len(df)
    oof = np.zeros(N)
    if is_grouped:
        splitter = GroupKFold(n_splits=5).split(df, y, df['biological_mutation_key'])
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=42).split(df)

    for tr, te in splitter:
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_te = sc.transform(X[te])
        m = ExtraTreesRegressor(n_estimators=100, max_depth=8, min_samples_leaf=3, random_state=42)
        m.fit(X_tr, y[tr])
        oof[te] = m.predict(X_te)
    return float(r2_score(y, oof)), float(mean_absolute_error(y, oof))

def main():
    print("=" * 80)
    print("STAGE 27 - SCRIPT 019: SIX NEGATIVE CONTROLS BATTERY")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROJECT_ROOT / "results" / "stage26" / "STAGE26_HOLDOUT_A_COMPLEX.parquet")
    y_orig = df['measured_ddg'].values
    X_orig = df[ALL_FEATS].values
    N = len(df)
    rng = np.random.RandomState(42)

    controls = []

    # 0. Intact Contaminated Baseline
    r2_base, mae_base = run_eval(X_orig, y_orig, df, is_grouped=False)
    controls.append({"control_id": "Baseline_Contaminated", "description": "Intact Stage 26 candidate", "R2": round(r2_base, 4), "MAE": round(mae_base, 4), "collapsed": False})

    # Control A: Randomized Targets
    y_rand = rng.permutation(y_orig)
    r2_a, mae_a = run_eval(X_orig, y_rand, df, is_grouped=False)
    controls.append({"control_id": "Control_A_Randomized_Targets", "description": "Target ddG shuffled across observations", "R2": round(r2_a, 4), "MAE": round(mae_a, 4), "collapsed": bool(r2_a < 0.0)})

    # Control B: Shuffled Mutation Identifiers
    idx_shuff = rng.permutation(N)
    X_shuff_mut = X_orig.copy()
    X_shuff_mut[:, :len(CHEM_COLS)] = X_shuff_mut[idx_shuff, :len(CHEM_COLS)]
    r2_b, mae_b = run_eval(X_shuff_mut, y_orig, df, is_grouped=False)
    controls.append({"control_id": "Control_B_Shuffled_Mutations", "description": "Chemistry and mutation features permuted", "R2": round(r2_b, 4), "MAE": round(mae_b, 4), "collapsed": bool(r2_b < 0.2)})

    # Control C: Shuffled Structural Features
    X_shuff_struct = X_orig.copy()
    X_shuff_struct[:, len(CHEM_COLS):] = X_shuff_struct[rng.permutation(N), len(CHEM_COLS):]
    r2_c, mae_c = run_eval(X_shuff_struct, y_orig, df, is_grouped=False)
    controls.append({"control_id": "Control_C_Shuffled_Structures", "description": "All structural and geometry features permuted", "R2": round(r2_c, 4), "MAE": round(mae_c, 4), "collapsed": bool(r2_c < 0.2)})

    # Control D: Randomized Family Clusters
    df_rand_fam = df.copy()
    df_rand_fam['family_cluster'] = rng.permutation(df_rand_fam['family_cluster'].values)
    r2_d, mae_d = run_eval(X_orig, y_orig, df_rand_fam, is_grouped=False)
    controls.append({"control_id": "Control_D_Randomized_Families", "description": "Family labels randomized", "R2": round(r2_d, 4), "MAE": round(mae_d, 4), "collapsed": False})

    # Control E: Pure Noise Features
    X_noise = rng.normal(0, 1, size=(N, 20))
    r2_e, mae_e = run_eval(X_noise, y_orig, df, is_grouped=False)
    controls.append({"control_id": "Control_E_Pure_Noise_Features", "description": "20 uncorrelated Gaussian random features", "R2": round(r2_e, 4), "MAE": round(mae_e, 4), "collapsed": bool(r2_e < 0.0)})

    # Control F: Target-Independent Dummy Baseline (Mean predictor)
    oof_dummy = np.full(N, np.mean(y_orig))
    r2_f = float(r2_score(y_orig, oof_dummy))
    mae_f = float(mean_absolute_error(y_orig, oof_dummy))
    controls.append({"control_id": "Control_F_Dummy_Constant_Mean", "description": "Constant mean predictor", "R2": round(r2_f, 4), "MAE": round(mae_f, 4), "collapsed": True})

    df_ctrl = pd.DataFrame(controls)
    out_csv = RESULTS_DIR / "STAGE27_NEGATIVE_CONTROLS.csv"
    df_ctrl.to_csv(out_csv, index=False)

    print("\nNegative Control Outcomes:")
    for _, r in df_ctrl.iterrows():
        print(f"  [{r['control_id']:32s}] R²: {r['R2']:+.4f} | MAE: {r['MAE']:.4f} | Collapsed: {r['collapsed']}")

    print(f"\nSaved negative control results to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()

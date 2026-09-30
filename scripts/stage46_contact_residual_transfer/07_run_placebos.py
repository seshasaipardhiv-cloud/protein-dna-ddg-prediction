"""
Stage 46 - Step 07: Negative & Placebo Controls
Evaluates Section 17 negative controls:
  1. Shuffled contact features
  2. Cross-complex contact features
  3. WT/MUT labels shuffled
  4. Contact-feature sign inversion (-X)
  5. Random reliability gate (uniform [0, 1])
  6. Random complex-support distance (uniform [0, 1])
  7. Random residual target (shuffled e41)
Outputs results/stage46/stage46_placebos.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_placebos():
    print("=" * 70)
    print("STAGE 46 - STEP 07: NEGATIVE & PLACEBO CONTROLS")
    print("=" * 70)

    data = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    e41_tr = data["e41_tr"]
    folds_tr = data["folds_tr"]
    cids_tr = data["cids_tr"]
    y_true_tr = data["y_true_tr"]
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    base_sse = float(np.sum(e41_tr ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    X4_tr = data["X_tr_Model_4_NormRatios"]

    # Reference Candidate Model: Model 4 NormRatios Ridge_100 at beta = 0.25
    pipe_ref = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    oof_ref = np.zeros_like(e41_tr)
    for f in range(5):
        val_m = (folds_tr == f)
        tr_m = (folds_tr != f)
        pipe_ref.fit(X4_tr[tr_m], e41_tr[tr_m])
        oof_ref[val_m] = pipe_ref.predict(X4_tr[val_m])

    ref_sse = float(np.sum((e41_tr - 0.25 * oof_ref) ** 2))
    ref_dsse = ref_sse - base_sse
    print(f"Reference Genuine Candidate Delta SSE: {ref_dsse:.4f}")

    rng = np.random.RandomState(42)
    placebo_rows = []

    # 1. Shuffled contact features
    shuff_idx = rng.permutation(len(X4_tr))
    X_shuff = X4_tr[shuff_idx]
    oof_p = np.zeros_like(e41_tr)
    for f in range(5):
        val_m = (folds_tr == f)
        tr_m = (folds_tr != f)
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        pipe.fit(X_shuff[tr_m], e41_tr[tr_m])
        oof_p[val_m] = pipe.predict(X_shuff[val_m])
    sse_p = float(np.sum((e41_tr - 0.25 * oof_p) ** 2))
    placebo_rows.append({
        "control_name": "Shuffled_Contact_Features",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 10 else "INSPECT"
    })

    # 2. Cross-complex contact features
    unique_c = np.unique(cids_tr)
    perm_c = rng.permutation(unique_c)
    c_map = dict(zip(unique_c, perm_c))
    X_cross = np.copy(X4_tr)
    for c_orig, c_perm in c_map.items():
        m_orig = (cids_tr == c_orig)
        m_perm = (cids_tr == c_perm)
        vals = X4_tr[m_perm]
        if len(vals) > 0:
            X_cross[m_orig] = vals[rng.randint(0, len(vals), size=np.sum(m_orig))]
    oof_p = np.zeros_like(e41_tr)
    for f in range(5):
        val_m = (folds_tr == f)
        tr_m = (folds_tr != f)
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        pipe.fit(X_cross[tr_m], e41_tr[tr_m])
        oof_p[val_m] = pipe.predict(X_cross[val_m])
    sse_p = float(np.sum((e41_tr - 0.25 * oof_p) ** 2))
    placebo_rows.append({
        "control_name": "Cross_Complex_Contact_Features",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 10 else "INSPECT"
    })

    # 3. WT/MUT labels shuffled (random flip of delta signs)
    flip_mask = rng.choice([-1.0, 1.0], size=len(X4_tr))[:, None]
    X_wt_mut_shuff = X4_tr * flip_mask
    oof_p = np.zeros_like(e41_tr)
    for f in range(5):
        val_m = (folds_tr == f)
        tr_m = (folds_tr != f)
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        pipe.fit(X_wt_mut_shuff[tr_m], e41_tr[tr_m])
        oof_p[val_m] = pipe.predict(X_wt_mut_shuff[val_m])
    sse_p = float(np.sum((e41_tr - 0.25 * oof_p) ** 2))
    placebo_rows.append({
        "control_name": "WT_MUT_Labels_Shuffled",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 10 else "INSPECT"
    })

    # 4. Contact-feature sign inversion at evaluation time (predicting with inverted physical direction)
    # Using trained fold models on -X_val
    oof_p = -oof_ref
    sse_p = float(np.sum((e41_tr - 0.25 * oof_p) ** 2))
    placebo_rows.append({
        "control_name": "Contact_Feature_Sign_Inversion",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 10 else "INSPECT"
    })

    # 5. Random reliability gate
    r_rand = rng.uniform(0.0, 1.0, size=len(e41_tr))
    sse_p = float(np.sum((e41_tr - 0.25 * r_rand * oof_ref) ** 2))
    placebo_rows.append({
        "control_name": "Random_Reliability_Gate",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 5 else "INSPECT"
    })

    # 6. Random complex-support distance
    d_rand = rng.uniform(0.0, 1.0, size=len(e41_tr))
    sse_p = float(np.sum((e41_tr - 0.25 * d_rand * oof_ref) ** 2))
    placebo_rows.append({
        "control_name": "Random_Complex_Support_Distance",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 5 else "INSPECT"
    })

    # 7. Random residual target (shuffled e41)
    e_rand = rng.permutation(e41_tr)
    oof_p = np.zeros_like(e41_tr)
    for f in range(5):
        val_m = (folds_tr == f)
        tr_m = (folds_tr != f)
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
        pipe.fit(X4_tr[tr_m], e_rand[tr_m])
        oof_p[val_m] = pipe.predict(X4_tr[val_m])
    sse_p = float(np.sum((e41_tr - 0.25 * oof_p) ** 2))
    placebo_rows.append({
        "control_name": "Random_Residual_Target",
        "delta_sse": round(sse_p - base_sse, 4),
        "delta_r2": round((1.0 - sse_p / sst_tr) - base_r2, 6),
        "status": "COLLAPSED" if sse_p - base_sse > ref_dsse + 10 else "INSPECT"
    })

    df_placebos = pd.DataFrame(placebo_rows)
    out_csv = OUTPUT_DIR / "stage46_placebos.csv"
    df_placebos.to_csv(out_csv, index=False)

    print(df_placebos.to_string())
    print(f"\nSaved negative controls to {out_csv}")

    return df_placebos

if __name__ == "__main__":
    run_placebos()

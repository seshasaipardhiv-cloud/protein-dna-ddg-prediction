"""
Stage 46 - Step 06: Component Decomposition Ablation
Evaluates Section 16 leave-one-feature-out ablations on the official contact features:
  - Full Official 4 (CN_mut_1, NP_wild_1_diff, ON, SC_wild_diff)
  - Drop CN_mut_1
  - Drop NP_wild_1_diff
  - Drop ON
  - Drop SC_wild_diff
Strictly evaluated on training OOF data.
Outputs results/stage46/stage46_component_decomposition.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_feature_decomposition_ablation():
    print("=" * 70)
    print("STAGE 46 - STEP 06: COMPONENT DECOMPOSITION ABLATION (OOF)")
    print("=" * 70)

    data = np.load(OUTPUT_DIR / "stage46_contact_features.npz")
    e41_tr = data["e41_tr"]
    folds_tr = data["folds_tr"]
    y_true_tr = data["y_true_tr"]
    sst_tr = float(np.sum((y_true_tr - np.mean(y_true_tr)) ** 2))
    base_sse = float(np.sum(e41_tr ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    X1_tr = data["X_tr_Model_1_Raw4"]
    feature_names = ["CN_mut_1", "NP_wild_1_diff", "ON", "SC_wild_diff"]

    ablation_configs = [
        ("Full_Official_4", list(range(4)), "None"),
        ("Leave_out_CN_mut_1", [1, 2, 3], "CN_mut_1"),
        ("Leave_out_NP_wild_1_diff", [0, 2, 3], "NP_wild_1_diff"),
        ("Leave_out_ON", [0, 1, 3], "ON"),
        ("Leave_out_SC_wild_diff", [0, 1, 2], "SC_wild_diff"),
    ]

    rows = []
    for tag, col_idx, dropped in ablation_configs:
        X_sub = X1_tr[:, col_idx]
        oof_preds = np.zeros_like(e41_tr)

        for f in range(5):
            val_m = (folds_tr == f)
            tr_m = (folds_tr != f)
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
            pipe.fit(X_sub[tr_m], e41_tr[tr_m])
            oof_preds[val_m] = pipe.predict(X_sub[val_m])

        r, p = pearsonr(oof_preds, e41_tr)

        # Evaluate at beta = 0.25
        corr_pred = 0.25 * oof_preds
        sse_c = float(np.sum((e41_tr - corr_pred) ** 2))
        r2_c = float(1.0 - sse_c / sst_tr)

        rows.append({
            "ablation": tag,
            "dropped_feature": dropped,
            "n_features": len(col_idx),
            "oof_pearson_r": round(float(r), 4),
            "p_val": float(p),
            "oof_sse": round(sse_c, 4),
            "oof_r2": round(r2_c, 6),
            "delta_sse": round(sse_c - base_sse, 4),
            "delta_r2": round(r2_c - base_r2, 6),
        })

    df_abl = pd.DataFrame(rows)
    out_csv = OUTPUT_DIR / "stage46_component_decomposition.csv"
    df_abl.to_csv(out_csv, index=False)

    print(df_abl[["ablation", "dropped_feature", "oof_pearson_r", "delta_sse", "delta_r2"]].to_string())
    print(f"\nSaved component decomposition ablation to {out_csv}")

    return df_abl

if __name__ == "__main__":
    run_feature_decomposition_ablation()

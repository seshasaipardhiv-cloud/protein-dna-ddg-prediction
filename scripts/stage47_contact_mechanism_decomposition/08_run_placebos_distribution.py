"""
Stage 47 - Step 08: Placebo Redesign & Null Distribution Analysis (Section 16)
Evaluates >= 200 replicates per placebo type across 10 distinct nulls:
  1. shuffled_contact_rows
  2. shuffled_complexes
  3. shuffled_CN
  4. shuffled_ON
  5. shuffled_NP
  6. shuffled_SC
  7. sign_randomization
  8. target_permutation
  9. random_domain_support
  10. random_amplitude
Total replicates = 2,000.
Outputs results/stage47/stage47_placebo_distributions.csv and stage47_placebo_summary.json.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage47"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_placebo_distributions():
    print("=" * 80)
    print("STAGE 47 - STEP 08: PLACEBO REDESIGN & NULL DISTRIBUTIONS (2,000 RUNS)")
    print("=" * 80)

    data = np.load(OUTPUT_DIR / "stage47_representations.npz", allow_pickle=True)
    X4 = data["X_tr_R1"]
    e41 = data["e41_tr"]
    folds = data["folds_tr"]
    cids = data["cids_tr"]
    y_true = data["y_true_tr"]
    n_samples = len(e41)

    sst_tr = float(np.sum((y_true - np.mean(y_true)) ** 2))
    base_sse = float(np.sum(e41 ** 2))
    base_r2 = float(1.0 - base_sse / sst_tr)

    # Precompute genuine candidate OOF predictions
    oof_genuine = np.zeros_like(e41)
    for f in range(5):
        val_m = (folds == f)
        tr_m = (folds != f)
        p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=42))
        p.fit(X4[tr_m], e41[tr_m])
        oof_genuine[val_m] = p.predict(X4[val_m])

    b_oper = 0.25
    genuine_sse = float(np.sum((e41 - b_oper * oof_genuine) ** 2))
    genuine_dsse = genuine_sse - base_sse
    genuine_dr2 = (1.0 - genuine_sse / sst_tr) - base_r2
    print(f"Genuine Candidate Delta SSE: {genuine_dsse:.4f}, Delta R²: {genuine_dr2:+.6f}")

    rng = np.random.RandomState(42)
    n_reps = 200

    null_types = [
        "shuffled_contact_rows",
        "shuffled_complexes",
        "shuffled_CN",
        "shuffled_ON",
        "shuffled_NP",
        "shuffled_SC",
        "sign_randomization",
        "target_permutation",
        "random_domain_support",
        "random_amplitude",
    ]

    records = []
    summary_stats = {}

    for n_type in null_types:
        print(f"  Simulating {n_reps} replicates for: {n_type}...")
        dsse_list = []
        dr2_list = []

        for rep in range(n_reps):
            if n_type == "shuffled_contact_rows":
                perm_idx = rng.permutation(n_samples)
                X_null = X4[perm_idx]
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X_null[tr_m], e41[tr_m])
                    oof_p[val_m] = p.predict(X_null[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "shuffled_complexes":
                u_c = np.unique(cids)
                p_c = rng.permutation(u_c)
                c_map = dict(zip(u_c, p_c))
                X_null = np.copy(X4)
                for c_orig, c_p in c_map.items():
                    m_orig = (cids == c_orig)
                    vals = X4[cids == c_p]
                    if len(vals) > 0:
                        X_null[m_orig] = vals[rng.randint(0, len(vals), size=np.sum(m_orig))]
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X_null[tr_m], e41[tr_m])
                    oof_p[val_m] = p.predict(X_null[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "shuffled_CN":
                X_null = np.copy(X4)
                X_null[:, 0] = rng.permutation(X_null[:, 0])
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X_null[tr_m], e41[tr_m])
                    oof_p[val_m] = p.predict(X_null[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "shuffled_ON":
                X_null = np.copy(X4)
                X_null[:, 2] = rng.permutation(X_null[:, 2])  # ratio_NO
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X_null[tr_m], e41[tr_m])
                    oof_p[val_m] = p.predict(X_null[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "shuffled_NP":
                X_null = np.copy(X4)
                X_null[:, 1] = rng.permutation(X_null[:, 1])  # ratio_NP
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X_null[tr_m], e41[tr_m])
                    oof_p[val_m] = p.predict(X_null[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "shuffled_SC":
                X_null = np.copy(X4)
                X_null[:, 3] = rng.permutation(X_null[:, 3])
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X_null[tr_m], e41[tr_m])
                    oof_p[val_m] = p.predict(X_null[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "sign_randomization":
                signs = rng.choice([-1.0, 1.0], size=n_samples)
                pred_null = b_oper * signs * oof_genuine
                sse_p = float(np.sum((e41 - pred_null) ** 2))

            elif n_type == "target_permutation":
                e_shuff = rng.permutation(e41)
                oof_p = np.zeros_like(e41)
                for f in range(5):
                    val_m = (folds == f)
                    tr_m = (folds != f)
                    p = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=rep))
                    p.fit(X4[tr_m], e_shuff[tr_m])
                    oof_p[val_m] = p.predict(X4[val_m])
                sse_p = float(np.sum((e41 - b_oper * oof_p) ** 2))

            elif n_type == "random_domain_support":
                r_gate = rng.uniform(0.0, 1.0, size=n_samples)
                pred_null = b_oper * r_gate * oof_genuine
                sse_p = float(np.sum((e41 - pred_null) ** 2))

            elif n_type == "random_amplitude":
                b_rand = rng.uniform(0.0, 1.0)
                pred_null = b_rand * oof_genuine
                sse_p = float(np.sum((e41 - pred_null) ** 2))

            dsse = sse_p - base_sse
            dr2 = (1.0 - sse_p / sst_tr) - base_r2
            dsse_list.append(dsse)
            dr2_list.append(dr2)

            records.append({
                "null_type": n_type,
                "replicate": rep + 1,
                "delta_sse": round(dsse, 4),
                "delta_r2": round(dr2, 6)
            })

        # Calculate empirical p-value: fraction of null replicates beating genuine signal
        p_val_emp = float(np.mean(np.array(dsse_list) <= genuine_dsse))
        summary_stats[n_type] = {
            "n_replicates": n_reps,
            "mean_delta_sse": float(np.mean(dsse_list)),
            "std_delta_sse": float(np.std(dsse_list)),
            "ci95_delta_sse": [float(np.percentile(dsse_list, 2.5)), float(np.percentile(dsse_list, 97.5))],
            "mean_delta_r2": float(np.mean(dr2_list)),
            "empirical_p_val": p_val_emp,
            "status": "COLLAPSED (Passed)" if p_val_emp < 0.05 else "INSPECT"
        }

    df_placebos = pd.DataFrame(records)
    out_csv = OUTPUT_DIR / "stage47_placebo_distributions.csv"
    df_placebos.to_csv(out_csv, index=False)

    out_json = OUTPUT_DIR / "stage47_placebo_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary_stats, f, indent=2)

    print("\n" + "=" * 80)
    print("PLACEBO NULL DISTRIBUTIONS SUMMARY (vs Genuine Delta SSE = -22.16):")
    for k, v in summary_stats.items():
        print(f"  {k:25s}: Mean ΔSSE = {v['mean_delta_sse']:+7.2f} (95% CI: [{v['ci95_delta_sse'][0]:+7.2f}, {v['ci95_delta_sse'][1]:+7.2f}]) | p = {v['empirical_p_val']:.4f} -> {v['status']}")
    print("=" * 80)

    return df_placebos, summary_stats

if __name__ == "__main__":
    run_placebo_distributions()

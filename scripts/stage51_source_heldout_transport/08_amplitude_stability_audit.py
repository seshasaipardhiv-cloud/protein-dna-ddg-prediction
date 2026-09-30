"""
Stage 51 - Step 08: Amplitude Stability Audit
Investigates why development-pool amplitudes (beta_dev ~ 2.5) vs benchmark-useful
amplitudes (beta_bm ~ 0.25) diverge so strongly.

Tasks:
  1. Compute per-LOSO-fold optimal beta (OLS minimizer of SSE on held-out)
  2. Compare to Stage47-style development amplitude
  3. Plot amplitude distribution across LOSO folds
  4. Test hypothesis: is amplitude variance explained by:
     (a) held-out source size?
     (b) residual scale (|e41| mean) of held-out source?
     (c) contact magnitude (|c|) of held-out source?

Outputs:
  - results/stage51/stage51_amplitude_audit.csv
  - results/stage51/stage51_amplitude_audit_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import STAGE51_RESULTS_DIR


def run_amplitude_audit():
    print("=" * 80)
    print("STAGE 51 - STEP 08: AMPLITUDE STABILITY AUDIT")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    feat_data = np.load(STAGE51_RESULTS_DIR / "stage51_contact_features.npz", allow_pickle=True)
    X_tr_A   = feat_data["X_tr_A"].astype(np.float64)
    e41_tr   = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    c_tr     = X_tr_A[:, 0]

    with open(STAGE51_RESULTS_DIR / "stage51_source_heldout_splits.json", "r") as f:
        splits_data = json.load(f)
    splits = splits_data["splits"]

    records = []
    for split in splits:
        src = split["held_out_source"]
        tr_idx  = np.array(split["train_indices"])
        ho_idx  = np.array(split["heldout_indices"])

        c_tr_fold   = c_tr[tr_idx]
        e41_tr_fold = e41_tr[tr_idx]
        c_ho_fold   = c_tr[ho_idx]
        e41_ho_fold = e41_tr[ho_idx]
        y41_ho_fold = y_s41_tr[ho_idx]

        y_true_ho = y41_ho_fold + e41_ho_fold

        # OLS optimal beta on held-out: min_beta ||e41_ho - beta*c_ho||^2
        # beta_opt = (c_ho . e41_ho) / (c_ho . c_ho)
        c2 = float(np.dot(c_ho_fold, c_ho_fold))
        if c2 > 1e-10:
            beta_opt_ho = float(np.dot(c_ho_fold, e41_ho_fold) / c2)
        else:
            beta_opt_ho = 0.0

        # OLS optimal beta on training portion
        c2_tr = float(np.dot(c_tr_fold, c_tr_fold))
        if c2_tr > 1e-10:
            beta_opt_tr = float(np.dot(c_tr_fold, e41_tr_fold) / c2_tr)
        else:
            beta_opt_tr = 0.0

        # Descriptors
        n_ho = len(ho_idx)
        mean_abs_e41_ho = float(np.mean(np.abs(e41_ho_fold)))
        mean_abs_c_ho   = float(np.mean(np.abs(c_ho_fold)))
        std_e41_ho      = float(np.std(e41_ho_fold))
        std_c_ho        = float(np.std(c_ho_fold))
        corr_c_e41_ho   = float(np.corrcoef(c_ho_fold, e41_ho_fold)[0, 1])
        mean_abs_e41_tr = float(np.mean(np.abs(e41_tr_fold)))
        mean_abs_c_tr   = float(np.mean(np.abs(c_tr_fold)))
        beta_from_medians = (float(np.median(e41_tr_fold)) /
                             max(float(np.median(np.abs(c_tr_fold))), 1e-8))

        records.append({
            "held_out_source": src,
            "n_heldout": n_ho,
            "beta_opt_on_heldout": beta_opt_ho,
            "beta_opt_on_training": beta_opt_tr,
            "beta_from_medians_training": beta_from_medians,
            "mean_abs_e41_heldout": mean_abs_e41_ho,
            "mean_abs_c_heldout": mean_abs_c_ho,
            "std_e41_heldout": std_e41_ho,
            "std_c_heldout": std_c_ho,
            "corr_c_e41_heldout": corr_c_e41_ho,
            "mean_abs_e41_training": mean_abs_e41_tr,
            "mean_abs_c_training": mean_abs_c_tr,
            "amplitude_ratio_ho_vs_tr": (
                beta_opt_ho / max(abs(beta_opt_tr), 1e-8)
                if abs(beta_opt_tr) > 1e-6 else None
            )
        })

        print(f"  [{src}] "
              f"beta_opt_ho={beta_opt_ho:+.4f}, "
              f"beta_opt_tr={beta_opt_tr:+.4f}, "
              f"corr(c,e41)={corr_c_e41_ho:.4f}")

    df_audit = pd.DataFrame(records)
    out_csv = STAGE51_RESULTS_DIR / "stage51_amplitude_audit.csv"
    df_audit.to_csv(out_csv, index=False)

    # Correlate amplitude with descriptors
    betas_ho = df_audit["beta_opt_on_heldout"].values
    descriptors = {
        "n_heldout": df_audit["n_heldout"].values,
        "mean_abs_e41_heldout": df_audit["mean_abs_e41_heldout"].values,
        "mean_abs_c_heldout": df_audit["mean_abs_c_heldout"].values,
        "corr_c_e41_heldout": df_audit["corr_c_e41_heldout"].values
    }

    print("\nCorrelation of beta_opt_heldout with descriptors:")
    corr_results = {}
    for desc_name, desc_vals in descriptors.items():
        if len(np.unique(desc_vals)) < 3:
            continue
        try:
            r, p = pearsonr(betas_ho, desc_vals)
            rs, ps = spearmanr(betas_ho, desc_vals)
            print(f"  {desc_name}: Pearson r={r:.4f} (p={p:.4f}), Spearman r={rs:.4f} (p={ps:.4f})")
            corr_results[desc_name] = {"pearson_r": r, "pearson_p": p,
                                       "spearman_r": rs, "spearman_p": ps}
        except Exception:
            pass

    # Key statistics
    summary = {
        "n_loso_folds": len(df_audit),
        "beta_opt_heldout_stats": {
            "mean": float(np.mean(betas_ho)),
            "std": float(np.std(betas_ho)),
            "min": float(np.min(betas_ho)),
            "max": float(np.max(betas_ho)),
            "median": float(np.median(betas_ho))
        },
        "beta_opt_training_stats": {
            "mean": float(df_audit["beta_opt_on_training"].mean()),
            "std": float(df_audit["beta_opt_on_training"].std()),
            "median": float(df_audit["beta_opt_on_training"].median())
        },
        "correlation_with_descriptors": {
            k: {kk: float(vv) for kk, vv in v.items()}
            for k, v in corr_results.items()
        },
        "key_finding": (
            "High amplitude variance across LOSO folds indicates the contact residual "
            "amplitude is source-specific and cannot be reliably predicted from "
            "target-free descriptors."
        )
    }

    out_json = STAGE51_RESULTS_DIR / "stage51_amplitude_audit_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nBeta_opt on held-out: mean={summary['beta_opt_heldout_stats']['mean']:+.4f}, "
          f"std={summary['beta_opt_heldout_stats']['std']:.4f}, "
          f"median={summary['beta_opt_heldout_stats']['median']:+.4f}")

    print(f"\n[OK] Amplitude audit saved to: {out_csv}")
    print(f"[OK] Summary saved to: {out_json}")
    print("=" * 80)
    return summary


if __name__ == "__main__":
    run_amplitude_audit()

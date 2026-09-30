"""
Stage 50 - Step 04: Target-Free Density Ratio Estimation & Importance Weighting
Implements Section 5:
  - Computes covariate shift density ratios w(x) = p_benchmark(x) / p_development(x)
      w(x) = [P(D=1|x) / (1 - P(D=1|x))] * (N_dev / N_bench)
  - Tests candidate weight clipping thresholds w_max in [1.5, 2.0, 3.0, 5.0, unbounded]
  - Normalizes weights to mean(w) = 1.0
  - Evaluates clipping thresholds via 5-fold development GroupKFold
  - Outputs:
      * results/stage50/stage50_density_ratios.csv
      * results/stage50/stage50_density_ratios.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N

def run_density_ratio():
    print("=" * 80)
    print("STAGE 50 - STEP 04: DENSITY RATIO ESTIMATION & CLIPPING SELECTION")
    print("=" * 80)

    # 1. Load Domain Probabilities
    pred_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_predictions.npz", allow_pickle=True)
    p_bm_tr = pred_data["p_bm_tr"].astype(np.float64)
    p_bm_bm = pred_data["p_bm_bm"].astype(np.float64)

    # Load contact features and development targets
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]] # CN, ON, NP
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    prior_ratio = float(TRAINING_PROTEIN_N) / float(BENCHMARK_N)

    # Raw density ratio: odds ratio * prior ratio
    eps = 1e-4
    p_clipped_tr = np.clip(p_bm_tr, eps, 1.0 - eps)
    raw_w_tr = (p_clipped_tr / (1.0 - p_clipped_tr)) * prior_ratio

    p_clipped_bm = np.clip(p_bm_bm, eps, 1.0 - eps)
    raw_w_bm = (p_clipped_bm / (1.0 - p_clipped_bm)) * prior_ratio

    print(f"Raw Training Density Ratios: min={raw_w_tr.min():.4f}, median={np.median(raw_w_tr):.4f}, mean={raw_w_tr.mean():.4f}, max={raw_w_tr.max():.4f}")

    # 2. Evaluate Clipping Thresholds inside Development 5-Fold GroupKFold
    clipping_candidates = [1.5, 2.0, 3.0, 5.0, 10.0, np.inf]
    gkf = GroupKFold(n_splits=5)
    u_cids = np.unique(cids_tr)

    clip_eval_records = []
    clipped_weights_dict = {}

    for w_max in clipping_candidates:
        w_name = f"w_max_{w_max}" if np.isfinite(w_max) else "unbounded"
        w_clipped = np.clip(raw_w_tr, 0.1, w_max)
        w_norm = w_clipped / np.mean(w_clipped)
        clipped_weights_dict[w_name] = w_norm

        # Evaluate performance of weighted contact specialist in GroupKFold
        oof_preds = np.zeros(len(e41_tr), dtype=np.float64)

        for fold in range(5):
            val_mask = (folds_tr == fold)
            tr_mask = ~val_mask

            X_f_tr, y_f_tr, w_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask], w_norm[tr_mask]
            X_f_val = X_tr_A[val_mask]

            model = Ridge(alpha=100.0, random_state=42)
            model.fit(X_f_tr, y_f_tr, sample_weight=w_f_tr)

            c_val = model.predict(X_f_val)

            # Fit optimal training fold amplitude
            c_tr = model.predict(X_f_tr)
            denom = np.sum(w_f_tr * (c_tr ** 2))
            beta_tr = np.sum(w_f_tr * c_tr * y_f_tr) / denom if denom > 1e-12 else 0.0

            oof_preds[val_mask] = beta_tr * c_val

        # Compute unweighted outer evaluation against e41_tr
        res = e41_tr - oof_preds
        sse = float(np.sum(res ** 2))
        s41_sse = float(np.sum(e41_tr ** 2))
        delta_sse = sse - s41_sse
        r = float(np.corrcoef(oof_preds, e41_tr)[0, 1])

        clip_eval_records.append({
            "w_max": float(w_max),
            "clipping_name": w_name,
            "mean_weight": float(np.mean(w_norm)),
            "std_weight": float(np.std(w_norm)),
            "max_weight": float(np.max(w_norm)),
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": delta_sse,
            "pearson_r": r
        })

    # Unweighted baseline comparison
    oof_unweighted = np.zeros(len(e41_tr), dtype=np.float64)
    for fold in range(5):
        val_mask = (folds_tr == fold)
        tr_mask = ~val_mask
        m = Ridge(alpha=100.0, random_state=42).fit(X_tr_A[tr_mask], e41_tr[tr_mask])
        c_tr = m.predict(X_tr_A[tr_mask])
        denom = np.sum(c_tr ** 2)
        beta_tr = np.sum(c_tr * e41_tr[tr_mask]) / denom if denom > 1e-12 else 0.0
        oof_unweighted[val_mask] = beta_tr * m.predict(X_tr_A[val_mask])

    sse_unweighted = float(np.sum((e41_tr - oof_unweighted) ** 2))
    delta_sse_unweighted = sse_unweighted - float(np.sum(e41_tr ** 2))
    r_unweighted = float(np.corrcoef(oof_unweighted, e41_tr)[0, 1])

    clip_eval_records.append({
        "w_max": 1.0,
        "clipping_name": "unweighted_reference",
        "mean_weight": 1.0,
        "std_weight": 0.0,
        "max_weight": 1.0,
        "outer_oof_sse": sse_unweighted,
        "delta_sse_vs_s41": delta_sse_unweighted,
        "pearson_r": r_unweighted
    })

    df_clip = pd.DataFrame(clip_eval_records).sort_values("outer_oof_sse")
    out_csv = STAGE50_RESULTS_DIR / "stage50_density_ratios.csv"
    df_clip.to_csv(out_csv, index=False)

    print(f"\n[OK] Density Ratio Clipping Evaluation saved to: {out_csv}")
    print("\nWeight Clipping Comparison (ranked by Outer OOF SSE):")
    print(df_clip[["clipping_name", "w_max", "max_weight", "outer_oof_sse", "delta_sse_vs_s41", "pearson_r"]].to_string(index=False))

    best_clip_row = df_clip.iloc[0]
    best_w_max = best_clip_row["w_max"]
    best_w_name = best_clip_row["clipping_name"]
    print(f"\nSelected Density Weighting Scheme: {best_w_name} (Delta SSE = {best_clip_row['delta_sse_vs_s41']:.4f})")

    # Final training weights with selected clipping
    final_w_tr = np.clip(raw_w_tr, 0.1, best_w_max)
    final_w_tr = final_w_tr / np.mean(final_w_tr)

    final_w_bm = np.clip(raw_w_bm, 0.1, best_w_max)
    final_w_bm = final_w_bm / np.mean(final_w_bm)

    out_npz = STAGE50_RESULTS_DIR / "stage50_density_ratios.npz"
    np.savez_compressed(
        out_npz,
        weights_tr=final_w_tr,
        weights_bm=final_w_bm,
        raw_weights_tr=raw_w_tr,
        raw_weights_bm=raw_w_bm,
        best_w_max=best_w_max,
        best_w_name=best_w_name
    )
    print(f"[OK] Density Ratios NPZ saved to: {out_npz}")
    print("=" * 80)

if __name__ == "__main__":
    run_density_ratio()

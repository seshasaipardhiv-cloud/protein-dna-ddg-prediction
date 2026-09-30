"""
Stage 50 - Step 11: Benchmark-Independent Candidate Competition
Implements Section 15:
  Pre-registers and evaluates Candidates A through I across nested 5-Fold GroupKFold on Development Data:
    Candidate A: Stage 41 baseline
    Candidate B: Stage 47-style contact residual (unweighted orthogonalized CN+ON+NP)
    Candidate C: Domain-weighted contact residual (unbounded density-weighted orthogonalized)
    Candidate D: Domain-weighted + normalized contact ratios
    Candidate E: Quantile/rank contact transport (quadratic rank map s(q))
    Candidate F: Sign-only transport (beta_0 = 0.20 * sign(c))
    Candidate G: Domain-gated sign transport (beta_0 = 0.25 * sign(c) * (1 - P(D=1|x)))
    Candidate H: Source-aware hierarchical transport (tau = 100.0)
    Candidate I: Best combination (Domain-weighted specialist + Quantile rank map)
  Outputs:
    - results/stage50/stage50_candidate_competition.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from scipy.stats import rankdata

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import STAGE50_RESULTS_DIR, BENCHMARK_N, TRAINING_PROTEIN_N
from src.models.stage48.models import Stage41Orthogonalizer

def run_candidate_competition():
    print("=" * 80)
    print("STAGE 50 - STEP 11: CANDIDATE COMPETITION (PRE-REGISTERED CANDIDATES A-I)")
    print("=" * 80)

    # 1. Load Data
    feat_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_features.npz", allow_pickle=True)
    X_tr_A = feat_data["X_tr_A"][:, [0, 1, 2]]
    X_tr_full = feat_data["X_tr_full"]
    e41_tr = feat_data["e41_tr"].astype(np.float64)
    y_s41_tr = feat_data["y_s41_tr"].astype(np.float64)
    cids_tr = feat_data["cids_tr"]
    folds_tr = feat_data["folds_tr"]

    weight_data = np.load(STAGE50_RESULTS_DIR / "stage50_density_ratios.npz", allow_pickle=True)
    w_tr = weight_data["weights_tr"].astype(np.float64)

    domain_data = np.load(STAGE50_RESULTS_DIR / "stage50_domain_predictions.npz", allow_pickle=True)
    p_bm_tr = domain_data["p_bm_tr"].astype(np.float64)

    df_meta = pd.read_csv(PROJECT_ROOT / "data" / "expanded" / "expanded_train_pool.csv")
    sources_tr = df_meta["source"].values

    tot = np.maximum(X_tr_full[:, 0], 1.0)[:, None]
    X_norm_ratios = X_tr_A / tot

    sse_s41 = float(np.sum(e41_tr ** 2))

    candidate_defs = [
        {"id": "A", "name": "Stage41_Baseline", "desc": "Permanent validated Stage 41 zero-shot baseline"},
        {"id": "B", "name": "Stage47_Style_Contact_Residual", "desc": "Unweighted orthogonalized CN+ON+NP specialist"},
        {"id": "C", "name": "Domain_Weighted_Residual", "desc": "Domain-weighted orthogonalized CN+ON+NP specialist"},
        {"id": "D", "name": "Domain_Weighted_Normalized_Ratios", "desc": "Domain-weighted normalized contact ratios"},
        {"id": "E", "name": "Quantile_Rank_Transport", "desc": "Quadratic rank mapping s(q) = b1*q + b2*q^2"},
        {"id": "F", "name": "Sign_Only_Transport", "desc": "Conservative sign transport: beta_0 = 0.20 * sign(c)"},
        {"id": "G", "name": "Domain_Gated_Sign_Transport", "desc": "beta_0 = 0.25 * sign(c) * (1 - P(D=1|x))"},
        {"id": "H", "name": "Source_Aware_Hierarchical", "desc": "Hierarchical shrinkage across training sources (tau=100)"},
        {"id": "I", "name": "DomainWeighted_Quantile_Combination", "desc": "Domain-weighted specialist + Quadratic rank mapping"}
    ]

    records = []

    for cand in candidate_defs:
        cid = cand["id"]
        cname = cand["name"]
        cdesc = cand["desc"]

        oof_preds = np.zeros(len(e41_tr), dtype=np.float64)

        if cid == "A":
            # Baseline: correction = 0
            oof_preds = np.zeros(len(e41_tr), dtype=np.float64)

        else:
            for fold in range(5):
                val_mask = (folds_tr == fold)
                tr_mask = ~val_mask

                X_f_tr, y_f_tr = X_tr_A[tr_mask], e41_tr[tr_mask]
                X_f_val = X_tr_A[val_mask]
                y_s41_f_tr = y_s41_tr[tr_mask]
                y_s41_f_val = y_s41_tr[val_mask]
                w_f_tr = w_tr[tr_mask]

                orth = Stage41Orthogonalizer().fit(y_s41_f_tr[:, None], X_f_tr)
                X_f_tr_res = orth.transform(y_s41_f_tr[:, None], X_f_tr)
                X_f_val_res = orth.transform(y_s41_f_val[:, None], X_f_val)

                if cid == "B":
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
                    c_tr = m.predict(X_f_tr_res)
                    c_val = m.predict(X_f_val_res)
                    beta = np.sum(c_tr * y_f_tr) / np.sum(c_tr ** 2)
                    oof_preds[val_mask] = beta * c_val

                elif cid == "C":
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr, sample_weight=w_f_tr)
                    c_tr = m.predict(X_f_tr_res)
                    c_val = m.predict(X_f_val_res)
                    beta = np.sum(w_f_tr * c_tr * y_f_tr) / np.sum(w_f_tr * (c_tr ** 2))
                    oof_preds[val_mask] = beta * c_val

                elif cid == "D":
                    X_r_tr = X_norm_ratios[tr_mask]
                    X_r_val = X_norm_ratios[val_mask]
                    m = Ridge(alpha=100.0, random_state=42).fit(X_r_tr, y_f_tr, sample_weight=w_f_tr)
                    c_tr = m.predict(X_r_tr)
                    c_val = m.predict(X_r_val)
                    beta = np.sum(w_f_tr * c_tr * y_f_tr) / np.sum(w_f_tr * (c_tr ** 2))
                    oof_preds[val_mask] = beta * c_val

                elif cid == "E":
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
                    c_tr = m.predict(X_f_tr_res)
                    c_val = m.predict(X_f_val_res)
                    abs_c_tr = np.abs(c_tr)
                    sorted_abs = np.sort(abs_c_tr)
                    q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
                    q_val = np.searchsorted(sorted_abs, np.abs(c_val)) / len(sorted_abs)
                    sign_tr = np.sign(c_tr)
                    sign_val = np.sign(c_val)
                    Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
                    Z_val = np.column_stack([sign_val * q_val, sign_val * (q_val ** 2)])
                    reg = LinearRegression(fit_intercept=False).fit(Z_tr, y_f_tr)
                    oof_preds[val_mask] = reg.predict(Z_val)

                elif cid == "F":
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
                    c_val = m.predict(X_f_val_res)
                    oof_preds[val_mask] = 0.20 * np.sign(c_val)

                elif cid == "G":
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
                    c_val = m.predict(X_f_val_res)
                    g_val = np.clip(1.0 - p_bm_tr[val_mask], 0.1, 1.0)
                    oof_preds[val_mask] = 0.25 * np.sign(c_val) * g_val

                elif cid == "H":
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr)
                    c_tr = m.predict(X_f_tr_res)
                    c_val = m.predict(X_f_val_res)
                    b_glob = np.sum(c_tr * y_f_tr) / np.sum(c_tr ** 2)
                    src_f_tr = sources_tr[tr_mask]
                    src_f_val = sources_tr[val_mask]
                    src_betas = {}
                    for s in np.unique(src_f_tr):
                        s_m = (src_f_tr == s)
                        n_s = np.sum(s_m)
                        c_s = c_tr[s_m]
                        y_s = y_f_tr[s_m]
                        b_s = np.sum(c_s * y_s) / np.sum(c_s ** 2) if np.sum(c_s ** 2) > 1e-12 else b_glob
                        lam = float(n_s) / (float(n_s) + 100.0)
                        src_betas[s] = lam * b_s + (1.0 - lam) * b_glob
                    b_val = np.array([src_betas.get(s, b_glob) for s in src_f_val])
                    oof_preds[val_mask] = b_val * c_val

                elif cid == "I":
                    # Domain-weighted specialist + Quadratic rank map
                    m = Ridge(alpha=100.0, random_state=42).fit(X_f_tr_res, y_f_tr, sample_weight=w_f_tr)
                    c_tr = m.predict(X_f_tr_res)
                    c_val = m.predict(X_f_val_res)
                    abs_c_tr = np.abs(c_tr)
                    sorted_abs = np.sort(abs_c_tr)
                    q_tr = (rankdata(abs_c_tr) - 0.5) / len(abs_c_tr)
                    q_val = np.searchsorted(sorted_abs, np.abs(c_val)) / len(sorted_abs)
                    sign_tr = np.sign(c_tr)
                    sign_val = np.sign(c_val)
                    Z_tr = np.column_stack([sign_tr * q_tr, sign_tr * (q_tr ** 2)])
                    Z_val = np.column_stack([sign_val * q_val, sign_val * (q_val ** 2)])
                    reg = LinearRegression(fit_intercept=False).fit(Z_tr, y_f_tr, sample_weight=w_f_tr)
                    oof_preds[val_mask] = reg.predict(Z_val)

        res = e41_tr - oof_preds
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s41
        r = float(np.corrcoef(oof_preds, e41_tr)[0, 1]) if cid != "A" else 0.0
        mae = float(np.mean(np.abs(res)))
        rmse = float(np.sqrt(np.mean(res ** 2)))

        records.append({
            "candidate_id": cid,
            "candidate_name": cname,
            "description": cdesc,
            "outer_oof_sse": sse,
            "delta_sse_vs_s41": delta_sse,
            "pearson_r": r,
            "mae": mae,
            "rmse": rmse
        })

    df_comp = pd.DataFrame(records).sort_values("outer_oof_sse")

    # Mark selection status
    status_list = []
    for i in range(len(df_comp)):
        if i == 0:
            status_list.append("PRE_REGISTERED_WINNER")
        elif i == 1:
            status_list.append("RUNNER_UP")
        else:
            status_list.append("ELIMINATED")
    df_comp["selection_status"] = status_list

    out_csv = STAGE50_RESULTS_DIR / "stage50_candidate_competition.csv"
    df_comp.to_csv(out_csv, index=False)

    print(f"\n[OK] Candidate Competition Leaderboard saved to: {out_csv}")
    print("\nLeaderboard (ranked strictly by development outer OOF SSE):")
    print(df_comp[["candidate_id", "candidate_name", "outer_oof_sse", "delta_sse_vs_s41", "pearson_r", "selection_status"]].to_string(index=False))

    winner = df_comp.iloc[0]
    print(f"\nSelected Pre-Registered Candidate: Candidate {winner['candidate_id']} ({winner['candidate_name']})")
    print("=" * 80)

if __name__ == "__main__":
    run_candidate_competition()

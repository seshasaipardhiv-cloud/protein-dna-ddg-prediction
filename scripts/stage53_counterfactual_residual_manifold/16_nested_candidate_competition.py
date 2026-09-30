"""
Stage 53 - Step 16: Nested Candidate Competition & Development Promotion Audit
Evaluates Candidates A through J strictly on development data:
  - Candidate A: Stage 47 baseline
  - Candidate B: Stage 47 + chemistry neighbourhood (Manifold A)
  - Candidate C: Stage 47 + geometry neighbourhood (Manifold B)
  - Candidate D: Stage 47 + mechanism neighbourhood (Manifold C)
  - Candidate E: Stage 47 + PCA neighbourhood (Manifold D)
  - Candidate F: Stage 47 + median four-manifold consensus
  - Candidate G: Stage 47 + consensus + sign gate (G_sign)
  - Candidate H: Stage 47 + consensus + sign + distance gate (G_sign * G_dist)
  - Candidate I: Stage 47 + full trust gate (G_final) + trust region (C_max)
  - Candidate J: Stage 47 + full trust gate + mutation-family conditioning
Produces results/stage53/stage53_candidate_competition.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics


def run_nested_candidate_competition():
    print("=" * 80)
    print("STAGE 53 - STEP 16: NESTED CANDIDATE COMPETITION (CANDIDATES A - J)")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_align = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_alignment_audit.csv")
    df_preds = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_neighbour_predictions.csv")
    df_cons = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_residual_consensus.csv")
    df_trust = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_trust_scores.csv")
    df_tuning = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_trust_region_tuning.csv")
    df_fam = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_family_conditioning.csv")

    y_true = df_align["y_true"].values
    y_s47 = df_align["y_stage47"].values
    folds = df_align["fold"].values
    cids = df_align["complex_id"].values
    N = len(df_align)

    best_cmax = float(df_tuning.loc[df_tuning["delta_sse"].idxmin(), "C_max"])
    best_lambda = float(df_fam.loc[df_fam["delta_sse_vs_s47"].idxmin(), "lambda"])

    # Base metrics
    m_base = compute_metrics(y_true, y_s47)
    base_sse = m_base["sse"]

    # Corrections for each candidate
    C_chem = df_preds["C_chem_med"].values
    C_geom = df_preds["C_geom_med"].values
    C_mech = df_preds["C_mech_med"].values
    C_pca = df_preds["C_pca_med"].values
    C_cons = df_cons["C_consensus"].values

    G_sign = df_trust["G_sign"].values
    G_dist = df_trust["G_distance"].values
    G_composite = df_trust["G_composite"].values
    G_final = df_trust["G_composite_final"].values

    # Candidates setup
    candidates = {}

    # Candidate A: Stage 47 baseline
    candidates["Candidate A (Stage 47 Baseline)"] = np.zeros(N)

    # Candidate B: Chemistry neighbourhood
    candidates["Candidate B (Chemistry Manifold)"] = C_chem

    # Candidate C: Geometry neighbourhood
    candidates["Candidate C (Geometry Manifold)"] = C_geom

    # Candidate D: Mechanism neighbourhood
    candidates["Candidate D (Mechanism Manifold)"] = C_mech

    # Candidate E: PCA neighbourhood
    candidates["Candidate E (PCA Manifold)"] = C_pca

    # Candidate F: Four-manifold consensus
    candidates["Candidate F (Median 4-Manifold Consensus)"] = C_cons

    # Candidate G: Consensus + Sign gate
    candidates["Candidate G (Consensus + Sign Gate)"] = G_sign * C_cons

    # Candidate H: Consensus + Sign + Distance gate
    candidates["Candidate H (Consensus + Sign + Distance Gate)"] = G_sign * G_dist * C_cons

    # Candidate I: Full trust gate + Trust region
    candidates["Candidate I (Full Trust Gate + Trust Region)"] = G_final * np.clip(C_cons, -best_cmax, best_cmax)

    # Candidate J: Candidate I + Mutation-family conditioning
    # Reconstruct family-conditioned correction
    wt = df_align["wild_type"].values
    mut = df_align["mutant"].values
    pda_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "pda_features_train.parquet")
    meta_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_tr['is_dna'].values
    pda_tr_prot = pda_tr[prot_mask].copy().reset_index(drop=True)
    d_charge = pda_tr_prot["delta_charge"].values
    AROMATIC_AAS = {'F', 'W', 'Y', 'H'}
    is_charge = (d_charge != 0)
    is_arom = np.array([(w in AROMATIC_AAS or m in AROMATIC_AAS) for w, m in zip(wt, mut)])
    fam_labels = np.zeros(N, dtype=int)
    fam_labels[is_charge & ~is_arom] = 1
    fam_labels[~is_charge & is_arom] = 2
    fam_labels[is_charge & is_arom] = 3

    cand_j_corr = np.zeros(N)
    for f in np.unique(folds):
        val_idx = (folds == f)
        tr_idx = ~val_idx
        for vi in np.where(val_idx)[0]:
            fid = fam_labels[vi]
            c_glob = C_cons[vi]
            if best_lambda == 0.0:
                c_eff = c_glob
            else:
                same_fam_tr = tr_idx & (fam_labels == fid) & (cids != cids[vi])
                if np.sum(same_fam_tr) >= 5:
                    c_fam = float(np.median(df_align.loc[same_fam_tr, "e_stage47"]))
                    c_eff = best_lambda * c_fam + (1.0 - best_lambda) * c_glob
                else:
                    c_eff = c_glob
            cand_j_corr[vi] = G_final[vi] * np.clip(c_eff, -best_cmax, best_cmax)

    candidates["Candidate J (Full Trust Gate + Family Conditioning)"] = cand_j_corr

    # Evaluate all candidates
    results = []
    print(f"\n{'Candidate':<55} | {'SSE':<9} | {'dSSE':<9} | {'R2':<8} | {'r':<7} | {'med|corr|':<10} | {'95%|corr|':<10}")
    print("-" * 115)

    winner_name = None
    winner_d_sse = float("inf")
    winner_corr = None

    for name, corr in candidates.items():
        y_pred = y_s47 + corr
        m = compute_metrics(y_true, y_pred)
        d_sse = m["sse"] - base_sse
        d_r2 = m["r2"] - m_base["r2"]
        abs_c = np.abs(corr)
        med_c = float(np.median(abs_c))
        p95_c = float(np.quantile(abs_c, 0.95))

        results.append({
            "candidate": name,
            "sse": m["sse"],
            "delta_sse": d_sse,
            "r2": m["r2"],
            "delta_r2": d_r2,
            "pearson_r": m["pearson_r"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "median_abs_corr": med_c,
            "p95_abs_corr": p95_c,
            "max_abs_corr": float(np.max(abs_c))
        })

        print(f"{name:<55} | {m['sse']:9.4f} | {d_sse:+9.4f} | {m['r2']:8.6f} | {m['pearson_r']:7.4f} | {med_c:10.5f} | {p95_c:10.5f}")

        # Section 25 Test C Stability constraint: median |corr| < 0.02 and 95th pct < 0.05
        # Candidates failing Test C cannot be promoted to benchmark evaluation
        passes_stability = (med_c < 0.02 and p95_c < 0.05)
        if passes_stability and (d_sse < winner_d_sse):
            winner_d_sse = d_sse
            winner_name = name
            winner_corr = corr

    # Fallback to Candidate A (baseline) if no candidate passes stability
    if winner_name is None:
        winner_name = "Candidate A (Stage 47 Baseline)"
        winner_corr = candidates[winner_name]
        winner_d_sse = 0.0

    df_comp = pd.DataFrame(results)
    out_csv = STAGE53_RESULTS_DIR / "stage53_candidate_competition.csv"
    df_comp.to_csv(out_csv, index=False)

    print("-" * 115)
    print(f"  [SAVED] {out_csv}")
    print(f"  Development Candidate Winner: {winner_name} (dSSE: {winner_d_sse:+.4f})")

    # Section 25 Critical Development Tests
    print("\n  CRITICAL DEVELOPMENT PROMOTION GATE AUDIT:")
    test_a_pass = (winner_d_sse < 0.0)
    print(f"    Test A (Outer CV dSSE < 0 vs Stage 47):       {'PASS' if test_a_pass else 'FAIL'} (dSSE = {winner_d_sse:+.4f})")

    winner_row = df_comp[df_comp["candidate"] == winner_name].iloc[0]
    test_c_pass = (winner_row["median_abs_corr"] < 0.02 and winner_row["p95_abs_corr"] < 0.05)
    print(f"    Test C (Correction Stability: med<0.02, p95<0.05): {'PASS' if test_c_pass else 'FAIL'} (med={winner_row['median_abs_corr']:.5f}, p95={winner_row['p95_abs_corr']:.5f})")

    # Save winner predictions for subsequent evaluation steps
    np.savez_compressed(
        STAGE53_RESULTS_DIR / "stage53_winner_dev_predictions.npz",
        winner_name=winner_name,
        winner_corr=winner_corr,
        y_pred=y_s47 + winner_corr,
        test_a_pass=test_a_pass,
        test_c_pass=test_c_pass,
        best_cmax=best_cmax,
        best_lambda=best_lambda
    )
    print("=" * 80)
    return winner_name


if __name__ == "__main__":
    run_nested_candidate_competition()

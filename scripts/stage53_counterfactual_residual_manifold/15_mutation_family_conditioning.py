"""
Stage 53 - Step 15: Mutation-Family Conditioning with Hierarchical Shrinkage
Tests whether partitioning by broad mutation families improves transport:
  - charge-changing vs non-charge-changing
  - aromatic vs non-aromatic
Requires >= 15 mutations and >= 5 independent complexes per group.
Applies shrinkage:
    C_g = lambda_g * C_g_local + (1 - lambda_g) * C_global
Produces results/stage53/stage53_family_conditioning.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR, compute_metrics


LAMBDA_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
AROMATIC_AAS = {'F', 'W', 'Y', 'H'}


def run_mutation_family_conditioning():
    print("=" * 80)
    print("STAGE 53 - STEP 15: MUTATION-FAMILY CONDITIONING WITH HIERARCHICAL SHRINKAGE")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_align = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_alignment_audit.csv")
    df_cons = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_residual_consensus.csv")
    df_trust = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_trust_scores.csv")
    tuning_df = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_trust_region_tuning.csv")

    best_cmax = float(tuning_df.loc[tuning_df["delta_sse"].idxmin(), "C_max"])
    print(f"  Using nested development-optimal C_max = {best_cmax:.3f}")

    y_true = df_align["y_true"].values
    y_s47 = df_align["y_stage47"].values
    cids = df_align["complex_id"].values
    folds = df_align["fold"].values
    unique_folds = np.unique(folds)

    C_global = df_cons["C_consensus"].values
    G_final = df_trust["G_composite_final"].values

    # Candidate I baseline (unconditioned, global consensus)
    corr_cand_i = G_final * np.clip(C_global, -best_cmax, best_cmax)
    m_cand_i = compute_metrics(y_true, y_s47 + corr_cand_i)
    base_sse = compute_metrics(y_true, y_s47)["sse"]

    print(f"  Candidate I (Global) Dev SSE: {m_cand_i['sse']:.4f} | dSSE vs S47: {m_cand_i['sse'] - base_sse:+.4f}")

    # Build family definitions
    wt = df_align["wild_type"].values
    mut = df_align["mutant"].values

    # 1. Charge-changing
    pda_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "pda_features_train.parquet")
    meta_tr = pd.read_parquet(PROJECT_ROOT / "data" / "stage34" / "training_all_mutations.parquet")
    prot_mask = ~meta_tr['is_dna'].values
    pda_tr_prot = pda_tr[prot_mask].copy().reset_index(drop=True)
    d_charge = pda_tr_prot["delta_charge"].values

    is_charge_changing = (d_charge != 0)
    is_aromatic = np.array([(w in AROMATIC_AAS or m in AROMATIC_AAS) for w, m in zip(wt, mut)])

    # Construct broad categories: (charge_change, aromatic)
    family_labels = np.zeros(len(df_align), dtype=int)
    # 0: non-charge, non-aromatic
    # 1: charge-changing, non-aromatic
    # 2: non-charge, aromatic
    # 3: charge-changing, aromatic
    family_labels[is_charge_changing & ~is_aromatic] = 1
    family_labels[~is_charge_changing & is_aromatic] = 2
    family_labels[is_charge_changing & is_aromatic] = 3

    family_names = [
        "neutral_non_aromatic",
        "charge_changing_non_aromatic",
        "neutral_aromatic",
        "charge_changing_aromatic"
    ]

    # Verify requirements: >=15 mutations, >=5 complexes
    valid_families = {}
    print("\n  Mutation Family Census:")
    for f_id, name in enumerate(family_names):
        f_mask = (family_labels == f_id)
        cnt = np.sum(f_mask)
        n_c = len(np.unique(cids[f_mask]))
        meets_req = (cnt >= 15 and n_c >= 5)
        valid_families[f_id] = meets_req
        status = "VALID" if meets_req else "FALLBACK_TO_GLOBAL"
        print(f"    Family {f_id} ({name}): N={cnt:3d}, Complexes={n_c:3d} [{status}]")

    # Evaluate shrinkage parameter lambda_g across outer folds
    family_results = []
    best_lam = None
    best_d_sse_fam = float("inf")

    for lam in LAMBDA_GRID:
        oof_corr_fam = np.zeros_like(y_true)

        for f in unique_folds:
            val_idx = (folds == f)
            tr_idx = ~val_idx

            for val_i in np.where(val_idx)[0]:
                f_id = family_labels[val_i]
                c_glob = C_global[val_i]

                if not valid_families[f_id] or lam == 0.0:
                    c_eff = c_glob
                else:
                    # In-family cross-complex neighbours
                    # Compute family-specific local mean/median residual in training fold
                    same_fam_tr = tr_idx & (family_labels == f_id) & (cids != cids[val_i])
                    if np.sum(same_fam_tr) >= 5:
                        c_fam_local = float(np.median(df_align.loc[same_fam_tr, "e_stage47"]))
                        c_eff = lam * c_fam_local + (1.0 - lam) * c_glob
                    else:
                        c_eff = c_glob

                oof_corr_fam[val_i] = G_final[val_i] * np.clip(c_eff, -best_cmax, best_cmax)

        m_fam = compute_metrics(y_true, y_s47 + oof_corr_fam)
        d_sse_fam = m_fam["sse"] - base_sse
        d_sse_cand_i = m_fam["sse"] - m_cand_i["sse"]

        family_results.append({
            "lambda": lam,
            "sse": m_fam["sse"],
            "delta_sse_vs_s47": d_sse_fam,
            "delta_sse_vs_cand_i": d_sse_cand_i,
            "r2": m_fam["r2"],
            "pearson_r": m_fam["pearson_r"],
        })

        print(f"  Lambda={lam:.2f} | SSE: {m_fam['sse']:.4f} | dSSE vs S47: {d_sse_fam:+8.4f} | dSSE vs Cand I: {d_sse_cand_i:+8.4f} | r: {m_fam['pearson_r']:.4f}")

        if d_sse_fam < best_d_sse_fam:
            best_d_sse_fam = d_sse_fam
            best_lam = lam

    df_fam_res = pd.DataFrame(family_results)
    out_csv = STAGE53_RESULTS_DIR / "stage53_family_conditioning.csv"
    df_fam_res.to_csv(out_csv, index=False)

    print(f"\n  [SAVED] {out_csv}")
    print(f"  Development-optimal Lambda: {best_lam:.2f} (dSSE vs S47: {best_d_sse_fam:+.4f})")
    print("=" * 80)
    return best_lam


if __name__ == "__main__":
    run_mutation_family_conditioning()

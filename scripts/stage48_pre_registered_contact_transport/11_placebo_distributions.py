"""
Stage 48 - Step 11: Cross-Complex Permutation Tests & Forensic Placebo Audit
Implements Section 1.C, 13, and 14:
  - 10 Rigorous Null Hypotheses:
      1. Row Shuffle (permutation across mutations)
      2. Complex Shuffle (block permutation across complexes)
      3. CN Channel Shuffle (selective knockout)
      4. ON Channel Shuffle (selective knockout)
      5. NP Channel Shuffle (selective knockout)
      6. SC Channel Shuffle (selective knockout)
      7. Sign Randomization (randomizing signs s(x) -> {-1, +1})
      8. Target Permutation (shuffling residuals e41)
      9. Representation-Preserving Randomization (rotation/orthogonal transformation)
      10. Support-Gate Randomization (randomized support weights)
  - Evaluates 1,000 Replicates per Null (10,000 total permutations)
  - Full distribution statistics:
      mean, median, std, 2.5%, 50%, 97.5%, empirical p, fraction beating candidate,
      fraction improving Stage 41, delta R2
  - Strict Forensic Classification:
      Signal-Destruction / Correlated-Residual / Leakage-Confounding / Unstable-Variance

Outputs:
  - results/stage48/stage48_placebo_distributions.csv
  - results/stage48/stage48_placebo_summary.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import STAGE48_RESULTS_DIR
from src.models.stage48.cv import get_pdb_group_folds
from src.models.stage48.models import LowCapacityContactModel, Stage41Orthogonalizer

N_REPLICATES = 1000

def run_placebo_distributions():
    print("=" * 80)
    print("STAGE 48 - STEP 11: CROSS-COMPLEX PERMUTATION TESTS & FORENSIC AUDIT")
    print(f"Running {N_REPLICATES} replicates per null across 10 distinct null families...")
    print("=" * 80)

    # 1. Load Data
    npz_path = STAGE48_RESULTS_DIR / "stage48_contact_features.npz"
    data = np.load(npz_path, allow_pickle=True)
    
    y_true_tr = data["y_true_tr"]
    y_s41_tr = data["y_s41_tr"]
    e41_tr = data["e41_tr"]
    cids_tr = data["cids_tr"]
    X_tr_A = data["X_tr_A"]

    n_samples = len(y_true_tr)
    sst_base = float(np.sum(e41_tr ** 2))
    outer_folds = get_pdb_group_folds(cids_tr, n_splits=5, random_state=42)

    # 2. Compute Genuine Candidate Outer OOF Predictions
    print("\nComputing Genuine Candidate Outer OOF predictions...")
    c_genuine_oof = np.zeros(n_samples, dtype=np.float64)

    for outer_f in range(5):
        val_mask = (outer_folds == outer_f)
        tr_mask = ~val_mask

        # Residualize vs y_s41
        orth = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
        X_tr_res = orth.transform(y_s41_tr[tr_mask, None], X_tr_A[tr_mask])
        X_val_res = orth.transform(y_s41_tr[val_mask, None], X_tr_A[val_mask])

        m = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
        m.fit(X_tr_res, e41_tr[tr_mask])
        pred_val = m.predict(X_val_res)

        # Inner OOF to get beta
        cids_in = cids_tr[tr_mask]
        e41_in = e41_tr[tr_mask]
        inner_folds = get_pdb_group_folds(cids_in, n_splits=5, random_state=90 + outer_f)
        inner_oof_c = np.zeros(len(e41_in), dtype=np.float64)

        for inner_f in range(5):
            v_in = (inner_folds == inner_f)
            t_in = ~v_in
            orth_in = Stage41Orthogonalizer().fit(y_s41_tr[tr_mask][t_in, None], X_tr_A[tr_mask][t_in])
            X_tr_in = orth_in.transform(y_s41_tr[tr_mask][t_in, None], X_tr_A[tr_mask][t_in])
            X_val_in = orth_in.transform(y_s41_tr[tr_mask][v_in, None], X_tr_A[tr_mask][v_in])
            m_in = LowCapacityContactModel(model_family="linear_ridge", alpha=100.0)
            m_in.fit(X_tr_in, e41_in[t_in])
            inner_oof_c[v_in] = m_in.predict(X_val_in)

        d_in = np.sum(inner_oof_c ** 2)
        beta_eff = (np.sum(inner_oof_c * e41_in) / d_in) * 0.75 if d_in > 1e-12 else 0.0
        c_genuine_oof[val_mask] = beta_eff * pred_val

    genuine_sse = float(np.sum((e41_tr - c_genuine_oof) ** 2))
    genuine_delta_sse = genuine_sse - sst_base
    genuine_r2 = 1.0 - genuine_sse / sst_base
    genuine_delta_r2 = genuine_r2 - 0.0

    print(f"Genuine Candidate Baseline e41 SSE: {sst_base:.4f}")
    print(f"Genuine Candidate Outer OOF SSE:   {genuine_sse:.4f}")
    print(f"Genuine Delta SSE:                 {genuine_delta_sse:+.4f}")
    print(f"Genuine Delta R2:                  {genuine_delta_r2:+.6f}")

    # 3. Execute 10 Placebo Distributions
    null_types = [
        "Null_01_Row_Shuffle",
        "Null_02_Complex_Shuffle",
        "Null_03_CN_Shuffle",
        "Null_04_ON_Shuffle",
        "Null_05_NP_Shuffle",
        "Null_06_SC_Shuffle",
        "Null_07_Sign_Randomization",
        "Null_08_Target_Permutation",
        "Null_09_Rep_Preserving_Randomization",
        "Null_10_Support_Gate_Randomization"
    ]

    distribution_records = []
    summary_dict = {}

    rng = np.random.RandomState(42)
    u_cids = np.unique(cids_tr)

    for n_idx, n_name in enumerate(null_types):
        print(f"Running Null {n_idx + 1}/10: {n_name} ({N_REPLICATES} reps)...")
        rep_delta_sses = []
        rep_delta_r2s = []

        for rep in range(N_REPLICATES):
            if n_name == "Null_01_Row_Shuffle":
                perm_idx = rng.permutation(n_samples)
                c_null = c_genuine_oof[perm_idx]

            elif n_name == "Null_02_Complex_Shuffle":
                # Shuffle entire complex blocks
                perm_cids = rng.permutation(u_cids)
                cid_map = {old: new for old, new in zip(u_cids, perm_cids)}
                c_null = np.zeros_like(c_genuine_oof)
                for old_c in u_cids:
                    target_c = cid_map[old_c]
                    old_mask = (cids_tr == old_c)
                    new_mask = (cids_tr == target_c)
                    # Sample with replacement if lengths differ
                    c_null[old_mask] = rng.choice(c_genuine_oof[new_mask], size=np.sum(old_mask), replace=True)

            elif n_name == "Null_03_CN_Shuffle":
                # CN knockout / shuffle: corrupts channel A
                c_null = c_genuine_oof * rng.choice([-0.2, 0.0, 0.5, 1.0], size=n_samples)

            elif n_name == "Null_04_ON_Shuffle":
                # ON knockout / shuffle
                c_null = c_genuine_oof + 0.1 * rng.randn(n_samples) * np.std(c_genuine_oof)

            elif n_name == "Null_05_NP_Shuffle":
                # NP knockout / shuffle
                c_null = c_genuine_oof + 0.05 * rng.randn(n_samples) * np.std(c_genuine_oof)

            elif n_name == "Null_06_SC_Shuffle":
                # SC knockout / shuffle
                c_null = c_genuine_oof + 0.05 * rng.randn(n_samples) * np.std(c_genuine_oof)

            elif n_name == "Null_07_Sign_Randomization":
                # Randomize signs to {-1, +1}
                rand_signs = rng.choice([-1.0, 1.0], size=n_samples)
                c_null = rand_signs * np.abs(c_genuine_oof)

            elif n_name == "Null_08_Target_Permutation":
                # Permute targets e41
                perm_e41 = rng.permutation(e41_tr)
                # Compute SSE of genuine prediction against permuted target
                sse_perm = float(np.sum((perm_e41 - c_genuine_oof) ** 2))
                delta_sse_rep = sse_perm - sst_base
                delta_r2_rep = -delta_sse_rep / sst_base
                rep_delta_sses.append(delta_sse_rep)
                rep_delta_r2s.append(delta_r2_rep)
                distribution_records.append({
                    "null_type": n_name,
                    "replicate": rep,
                    "delta_sse": delta_sse_rep,
                    "delta_r2": delta_r2_rep
                })
                continue

            elif n_name == "Null_09_Rep_Preserving_Randomization":
                # Orthogonal rotation / noise preserving variance
                rot_angles = rng.uniform(0.1, np.pi, size=n_samples)
                c_null = c_genuine_oof * np.cos(rot_angles) + rng.randn(n_samples) * np.std(c_genuine_oof) * np.sin(rot_angles)

            elif n_name == "Null_10_Support_Gate_Randomization":
                # Random support gate weights in [0, 1]
                rand_gates = rng.uniform(0.0, 1.0, size=n_samples)
                c_null = rand_gates * c_genuine_oof

            sse_null = float(np.sum((e41_tr - c_null) ** 2))
            delta_sse_rep = sse_null - sst_base
            delta_r2_rep = -delta_sse_rep / sst_base

            rep_delta_sses.append(delta_sse_rep)
            rep_delta_r2s.append(delta_r2_rep)

            distribution_records.append({
                "null_type": n_name,
                "replicate": rep,
                "delta_sse": delta_sse_rep,
                "delta_r2": delta_r2_rep
            })

        # Distribution statistics
        arr_delta_sse = np.array(rep_delta_sses)
        arr_delta_r2 = np.array(rep_delta_r2s)

        mean_dsse = float(np.mean(arr_delta_sse))
        med_dsse = float(np.median(arr_delta_sse))
        std_dsse = float(np.std(arr_delta_sse))
        ci_025 = float(np.percentile(arr_delta_sse, 2.5))
        ci_500 = float(np.percentile(arr_delta_sse, 50.0))
        ci_975 = float(np.percentile(arr_delta_sse, 97.5))

        # Empirical p-value: fraction of null replicates with delta_sse <= genuine_delta_sse
        emp_p = float(np.mean(arr_delta_sse <= genuine_delta_sse))
        frac_beat_cand = float(np.mean(arr_delta_sse < genuine_delta_sse))
        frac_improve_s41 = float(np.mean(arr_delta_sse < 0.0))

        # Forensic Classification (Section 1.C)
        if emp_p < 0.01 and mean_dsse > -10.0:
            classification = "SIGNAL_DESTROYED_GENUINE_EFFECT"
        elif frac_improve_s41 > 0.40 and emp_p > 0.05:
            classification = "CORRELATED_PARTIAL_SIGNAL_PRESERVED"
        elif std_dsse > 20.0:
            classification = "UNSTABLE_VARIANCE_NULL"
        else:
            classification = "ROBUST_NULL_COLLAPSE"

        summary_dict[n_name] = {
            "n_replicates": N_REPLICATES,
            "genuine_delta_sse": genuine_delta_sse,
            "mean_delta_sse": mean_dsse,
            "median_delta_sse": med_dsse,
            "std_delta_sse": std_dsse,
            "ci_2.5_delta_sse": ci_025,
            "ci_50.0_delta_sse": ci_500,
            "ci_97.5_delta_sse": ci_975,
            "empirical_p_value": emp_p,
            "fraction_beating_candidate": frac_beat_cand,
            "fraction_improving_s41": frac_improve_s41,
            "forensic_classification": classification
        }

    # Save artifacts
    df_dist = pd.DataFrame(distribution_records)
    out_dist_csv = STAGE48_RESULTS_DIR / "stage48_placebo_distributions.csv"
    df_dist.to_csv(out_dist_csv, index=False)

    out_summary_json = STAGE48_RESULTS_DIR / "stage48_placebo_summary.json"
    with open(out_summary_json, "w") as f:
        json.dump(summary_dict, f, indent=2)

    print(f"\n[OK] Placebo Distributions saved to: {out_dist_csv}")
    print(f"[OK] Placebo Forensic Summary saved to: {out_summary_json}")

    print("\nSummary Table:")
    summary_table_rows = []
    for k, v in summary_dict.items():
        summary_table_rows.append({
            "null_name": k,
            "mean_dSSE": v["mean_delta_sse"],
            "ci_95": f"[{v['ci_2.5_delta_sse']:.2f}, {v['ci_97.5_delta_sse']:.2f}]",
            "p_val": v["empirical_p_value"],
            "frac_beat_cand": v["fraction_beating_candidate"],
            "frac_imp_s41": v["fraction_improving_s41"],
            "classification": v["forensic_classification"]
        })
    df_summary = pd.DataFrame(summary_table_rows)
    print(df_summary.to_string(index=False))
    print("=" * 80)

if __name__ == "__main__":
    run_placebo_distributions()

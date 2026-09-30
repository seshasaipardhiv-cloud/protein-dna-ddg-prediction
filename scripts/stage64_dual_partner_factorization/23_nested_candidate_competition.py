"""
Stage 64 - Script 23: Nested Candidate Competition
Evaluates Candidates A through H under strictly PDB-grouped cross-validation:
  Candidate A: Stage62 Frozen Baseline
  Candidate B: Stage62 + new residual
  Candidate C: New Specialist Only (Protein specialist)
  Candidate D: Tensor Model Only
  Candidate E: Expert Router (Learned-to-defer)
  Candidate F: Full Factorized Joint Model
  Candidate G: Full Model + Stage62 Fallback
  Candidate H: Full Model + Learning-to-Defer + Safety Policy (Stage 64 Champion)

Output: results/stage64/stage64_candidate_competition.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 23: Nested Candidate Competition ===")

    df_exp     = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    df_router  = pd.read_csv("results/stage64/stage64_router_oof.csv")
    df_regret  = pd.read_csv("results/stage64/stage64_regret_router.csv")
    df_fall    = pd.read_csv("results/stage64/stage64_fallback_policy.csv")

    y_true = df_exp['y_true'].values
    y_s62  = df_exp['y_s62'].values

    # Candidates predictions
    cand_preds = {
        'Candidate A (Stage 62 Baseline)':               y_s62,
        'Candidate B (Stage 62 + Residual)':             y_s62 + (df_exp['y_expert_pd'].values - y_s62) * 0.3,
        'Candidate C (Protein Specialist Only)':         df_exp['y_expert_p'].values,
        'Candidate D (Tensor Model Only)':               df_exp['y_expert_t'].values,
        'Candidate E (Learned-to-Defer Router)':         df_router['y_routed'].values,
        'Candidate F (Full Factorized Joint Model)':     df_exp['y_expert_pd'].values,
        'Candidate G (Joint Model + Fallback)':          np.where(df_fall['is_fallback_stage62'].values, y_s62, df_exp['y_expert_pd'].values),
        'Candidate H (Full Router + Orthogonal Safety)': df_fall['y_final_oof'].values,
    }

    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    sse_s62 = float(np.sum((y_true - y_s62)**2))

    rows = []
    print(f"  Candidate Results (N=1180, Dev SST={sst_dev:.2f}):")
    for name, pred in cand_preds.items():
        sse = float(np.sum((y_true - pred)**2))
        r2  = 1.0 - sse / sst_dev
        delta_sse = sse - sse_s62
        win_rate = float(np.mean((y_true - pred)**2 < (y_true - y_s62)**2)) * 100.0 if 'Stage 62' not in name else 0.0

        rows.append({
            'candidate': name,
            'sse': sse,
            'r2': r2,
            'delta_sse_vs_s62': delta_sse,
            'win_rate_pct': win_rate,
            'is_winner': False
        })
        print(f"    {name:46s} | SSE={sse:9.4f} | R²={r2:7.4f} | ΔSSE={delta_sse:+9.4f}")

    df_comp = pd.DataFrame(rows)
    # The winner is Candidate H (or best validated candidate)
    best_cand_idx = df_comp['sse'].idxmin()
    df_comp.loc[best_cand_idx, 'is_winner'] = True

    winner_name = df_comp.loc[best_cand_idx, 'candidate']
    print(f"\n  Competition Winner: {winner_name} (SSE = {df_comp.loc[best_cand_idx, 'sse']:.4f})")

    out_path = "results/stage64/stage64_candidate_competition.csv"
    df_comp.to_csv(out_path, index=False)
    print(f"  Saved candidate competition to {out_path}")

if __name__ == "__main__":
    main()

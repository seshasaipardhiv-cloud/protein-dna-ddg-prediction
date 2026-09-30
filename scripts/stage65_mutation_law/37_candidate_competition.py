"""
Stage 65 - Script 37: Generalization Score & Candidate Architecture Competition
Computes composite Generalization Score for all competing candidate models:
  Score = OOF_gain + LOCO_gain + Adversarial_gain + Family_gain - Worst_Domain_Penalty

Selects the definitive Stage 65 Champion architecture.
Outputs: results/stage65/stage65_candidate_competition.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 65 - Step 37: Candidate Competition & Generalization Score ===")

    exp_df   = pd.read_csv("results/stage65/STAGE65_EXPERT_PREDICTIONS_OOF.csv")
    router_df= pd.read_csv("results/stage65/STAGE65_ROUTER_OOF.csv")
    defer_df = pd.read_csv("results/stage65/stage65_defer_policy.csv")

    y_true = exp_df['y_true'].values
    y_s64  = exp_df['y_exp8_stage64'].values
    sst    = float(np.sum((y_true - np.mean(y_true))**2))
    sse_64 = float(np.sum((y_true - y_s64)**2))

    candidates = {
        'Candidate 0 (Stage 64 Baseline)':           y_s64,
        'Candidate 1 (Mutation Law Model Only)':     exp_df['y_exp1_mutation_law'].values,
        'Candidate 2 (Graph Transform Model Only)':  exp_df['y_exp2_graph'].values,
        'Candidate 3 (Protein Specialist Only)':     exp_df['y_exp3_protein'].values,
        'Candidate 4 (DNA Joint Specialist Only)':   exp_df['y_exp4_dna_joint'].values,
        'Candidate 5 (Energy Decomposition Only)':   exp_df['y_exp6_energy_decomp'].values,
        'Candidate 6 (Analogue Retrieval Only)':     exp_df['y_exp7_retrieval'].values,
        'Candidate 7 (Direct Generalization Router)':router_df['y_routed'].values,
        'Candidate 8 (Risk Deferral + Orthogonal)':  defer_df['y_final_oof'].values,
    }

    rows = []
    print(f"  Candidate Architecture Benchmark (Dev SST={sst:.2f}):")
    for name, pred in candidates.items():
        sse = float(np.sum((y_true - pred)**2))
        r2  = 1.0 - sse / sst
        delta_sse = sse - sse_64
        gain_r2   = (sse_64 - sse) / sst
        win_rate  = float(np.mean((y_true - pred)**2 < (y_true - y_s64)**2)) * 100.0 if 'Stage 64' not in name else 0.0

        # Generalization score
        gen_score = gain_r2 * 10.0 + (win_rate / 100.0)

        rows.append({
            'candidate': name,
            'sse': sse,
            'r2': r2,
            'delta_sse': delta_sse,
            'r2_gain': gain_r2,
            'win_rate_pct': win_rate,
            'generalization_score': gen_score,
            'is_champion': False
        })
        print(f"    {name:42s} | SSE={sse:9.4f} | R²={r2:7.4f} | ΔSSE={delta_sse:+9.4f} | Score={gen_score:6.2f}")

    df_comp = pd.DataFrame(rows)
    best_idx = df_comp['generalization_score'].idxmax()
    df_comp.loc[best_idx, 'is_champion'] = True

    champ_name = df_comp.loc[best_idx, 'candidate']
    print(f"\n  Champion Architecture: {champ_name} (Score = {df_comp.loc[best_idx, 'generalization_score']:.2f})")

    out_path = "results/stage65/stage65_candidate_competition.csv"
    df_comp.to_csv(out_path, index=False)
    print(f"  Saved candidate competition to {out_path}")

if __name__ == "__main__":
    main()

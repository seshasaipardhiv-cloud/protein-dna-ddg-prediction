"""
Stage 64 - Script 24: Critical Ablation Ladder
Evaluates the incremental performance contribution of each model architectural layer:
  Step 1: Protein only
  Step 2: DNA only
  Step 3: Protein + DNA (concatenated linear)
  Step 4: Protein x DNA tensor (low-rank interaction)
  Step 5: Protein x DNA tensor + environment clusters
  Step 6: Full factorization (matrix completion + 4 factors)
  Step 7: Full factorization + router
  Step 8: Full factorization + router + Stage62 fallback policy

Reports delta SSE after each progressive step.
Outputs: results/stage64/stage64_ablation_ladder.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 24: Critical Ablation Ladder ===")

    df_exp    = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    df_router = pd.read_csv("results/stage64/stage64_router_oof.csv")
    df_fall   = pd.read_csv("results/stage64/stage64_fallback_policy.csv")

    y_true = df_exp['y_true'].values
    y_s62  = df_exp['y_s62'].values
    sse_s62 = float(np.sum((y_true - y_s62)**2))

    # Ladder steps:
    # 1. Protein only
    pred_step1 = df_exp['y_expert_p'].values
    # 2. DNA only (for protein mutations, DNA context only)
    envs = np.load("results/stage64/stage64_partner_environments.npz")
    from sklearn.linear_model import RidgeCV
    reg_dna = RidgeCV().fit(envs['E_prot_tr'], y_true)
    pred_step2 = reg_dna.predict(envs['E_prot_tr'])
    # 3. Protein + DNA
    prot_npz = np.load("results/stage64/stage64_protein_transformations.npz")
    X_pd = np.hstack([prot_npz['X_prot_tr'], envs['E_prot_tr']])
    reg_pd = RidgeCV().fit(X_pd, y_true)
    pred_step3 = reg_pd.predict(X_pd)
    # 4. Protein x DNA tensor
    pred_step4 = df_exp['y_expert_t'].values
    # 5. Protein x DNA tensor + environment
    pred_step5 = df_exp['y_expert_m'].values
    # 6. Full factorization
    pred_step6 = df_exp['y_expert_pd'].values
    # 7. Full factorization + router
    pred_step7 = df_router['y_routed'].values
    # 8. Full factorization + router + Stage 62 fallback
    pred_step8 = df_fall['y_final_oof'].values

    steps = [
        ("Step 0: Stage 62 Baseline",              y_s62),
        ("Step 1: Protein only",                  pred_step1),
        ("Step 2: DNA context only",              pred_step2),
        ("Step 3: Protein + DNA linear",          pred_step3),
        ("Step 4: Protein x DNA tensor",          pred_step4),
        ("Step 5: Tensor + environment matrix",   pred_step5),
        ("Step 6: Full factorization (4-factor)", pred_step6),
        ("Step 7: Full factorization + router",   pred_step7),
        ("Step 8: Full + router + fallback",      pred_step8),
    ]

    rows = []
    prev_sse = sse_s62
    print(f"  Ablation Progression:")
    for name, pred in steps:
        sse = float(np.sum((y_true - pred)**2))
        step_delta = sse - prev_sse
        total_delta = sse - sse_s62

        rows.append({
            'step': name,
            'sse': sse,
            'step_delta_sse': step_delta,
            'total_delta_sse_vs_s62': total_delta
        })
        print(f"    {name:38s} | SSE={sse:9.4f} | Step Δ={step_delta:+9.4f} | Total Δ={total_delta:+9.4f}")
        prev_sse = sse

    df_ladder = pd.DataFrame(rows)
    out_path = "results/stage64/stage64_ablation_ladder.csv"
    df_ladder.to_csv(out_path, index=False)
    print(f"  Saved ablation ladder to {out_path}")

if __name__ == "__main__":
    main()

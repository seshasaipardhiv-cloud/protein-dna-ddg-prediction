"""
Stage 64 - Script 20: Train Regret-Minimizing Router
Minimizes expected regret:
  R(k | x) = E[L_k - min_j L_j | x]
where L_k = (y - y_k)^2.

Selects expert k* = argmin_k R(k | x).
Evaluates against Stage 62 baseline and learned-to-defer router.

Outputs: results/stage64/stage64_regret_router.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 64 - Step 20: Train Regret-Minimizing Router ===")

    df_exp = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    prot_npz = np.load("results/stage64/stage64_protein_transformations.npz")
    envs_npz = np.load("results/stage64/stage64_partner_environments.npz")
    tensors  = np.load("results/stage64/stage64_tensor_embeddings.npz")

    X_trans = prot_npz['X_prot_tr']
    E_dna   = envs_npz['E_prot_tr']
    U_p     = tensors['U_p_tr']
    V_e     = tensors['V_e_tr']
    X_router = np.hstack([X_trans[:, :10], E_dna, U_p, V_e])

    y_true = df_exp['y_true'].values
    y_s62  = df_exp['y_s62'].values
    folds  = df_exp['fold'].values

    all_experts = ['s62', 'expert_p', 'expert_pd', 'expert_t', 'expert_m']

    # Compute empirical losses L_k = (y - y_k)^2
    losses = {}
    for exp in all_experts:
        pred_col = 'y_s62' if exp == 's62' else f'y_{exp}'
        losses[exp] = (y_true - df_exp[pred_col].values)**2

    # Oracle best loss per sample
    min_loss = np.minimum.reduce([losses[exp] for exp in all_experts])

    # Regrets: R_{i,k} = L_{i,k} - min_j L_{i,j}
    regrets = {exp: losses[exp] - min_loss for exp in all_experts}

    # Predict regret R(k | x) OOF across folds
    pred_regret_oof = {exp: np.zeros(len(y_true), dtype=np.float32) for exp in all_experts}

    unique_folds = sorted(np.unique(folds))
    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_router[tr])
        X_va_s = scaler.transform(X_router[va])

        for exp in all_experts:
            reg = RidgeCV(alphas=np.logspace(-2, 3, 20))
            reg.fit(X_tr_s, regrets[exp][tr])
            pred_regret_oof[exp][va] = reg.predict(X_va_s)

    # Choice: k* = argmin_k R(k | x)
    routed_pred = np.zeros(len(y_true), dtype=np.float32)
    chosen_expert = []

    for i in range(len(y_true)):
        best_exp = 's62'
        min_r = pred_regret_oof['s62'][i]

        for exp in all_experts:
            if pred_regret_oof[exp][i] < min_r - 0.02: # small margin favoring stability
                min_r = pred_regret_oof[exp][i]
                best_exp = exp

        chosen_expert.append(best_exp)
        pred_col = 'y_s62' if best_exp == 's62' else f'y_{best_exp}'
        routed_pred[i] = df_exp.loc[i, pred_col]

    sse_s62    = float(np.sum((y_true - y_s62)**2))
    sse_regret = float(np.sum((y_true - routed_pred)**2))
    delta_sse  = sse_regret - sse_s62

    print(f"  Regret Router Results (OOF, N=1180):")
    print(f"    Stage62 Baseline SSE: {sse_s62:.4f}")
    print(f"    Regret Router SSE:    {sse_regret:.4f}")
    print(f"    Delta SSE:            {delta_sse:+.4f} (improvement = {-delta_sse:+.4f})")
    print(f"    Chosen expert counts: {pd.Series(chosen_expert).value_counts().to_dict()}")

    out_df = pd.DataFrame({
        'canon_key': df_exp['canon_key'].values,
        'complex_id': df_exp['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_s62': y_s62,
        'y_regret_routed': routed_pred,
        'chosen_expert': chosen_expert,
    })
    for exp in all_experts:
        out_df[f'pred_regret_{exp}'] = pred_regret_oof[exp]

    out_path = "results/stage64/stage64_regret_router.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved regret router results to {out_path}")

if __name__ == "__main__":
    main()

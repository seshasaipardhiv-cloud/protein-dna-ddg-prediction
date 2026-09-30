"""
Stage 64 - Script 19: Train Learned-to-Defer Router
Trains a target-free router to predict the counterfactual utility / advantage of each candidate expert:
  P(U_k > 0 | X) and E[U_k | X]

At inference:
  Selects k* = argmax_k E[U_k | X]
  If max_k E[U_k | X] <= 0 (or lower confidence bound <= 0), Defers to STAGE62_FALLBACK.

Trained strictly with PDB-grouped cross-validation on OOF utility labels.
Zero target leakage.
Outputs: results/stage64/stage64_router_oof.csv
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 64 - Step 19: Train Learned-to-Defer Router ===")

    # Load data
    df_exp = pd.read_csv("results/stage64/stage64_expert_predictions_oof.csv")
    df_adv = pd.read_csv("results/stage64/stage64_expert_advantage.csv")
    prot_npz = np.load("results/stage64/stage64_protein_transformations.npz")
    envs_npz = np.load("results/stage64/stage64_partner_environments.npz")
    tensors  = np.load("results/stage64/stage64_tensor_embeddings.npz")

    # Features for router (target-free structural and mutation descriptors)
    X_trans = prot_npz['X_prot_tr'] # (1180, 55)
    E_dna   = envs_npz['E_prot_tr']  # (1180, 12)
    U_p     = tensors['U_p_tr']      # (1180, 4)
    V_e     = tensors['V_e_tr']      # (1180, 4)
    X_router = np.hstack([X_trans[:, :10], E_dna, U_p, V_e]) # (1180, 30)

    y_true = df_exp['y_true'].values
    y_s62  = df_exp['y_s62'].values
    folds  = df_exp['fold'].values

    experts = ['expert_p', 'expert_pd', 'expert_t', 'expert_m']

    # Predict advantage E[U_k | X] strictly OOF across folds
    pred_adv_oof = {exp: np.zeros(len(y_true), dtype=np.float32) for exp in experts}
    pred_prob_oof = {exp: np.zeros(len(y_true), dtype=np.float32) for exp in experts}

    unique_folds = sorted(np.unique(folds))
    print(f"  Training Router across {len(unique_folds)} folds ({X_router.shape[1]} router features)...")

    for f in unique_folds:
        tr = (folds != f)
        va = (folds == f)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_router[tr])
        X_va_s = scaler.transform(X_router[va])

        for exp in experts:
            u_tr = df_adv.loc[tr, f'adv_{exp}'].values
            b_tr = df_adv.loc[tr, f'is_better_{exp}'].values

            # Advantage regressor
            reg = RidgeCV(alphas=np.logspace(-2, 3, 20))
            reg.fit(X_tr_s, u_tr)
            pred_adv_oof[exp][va] = reg.predict(X_va_s)

            # Win probability classifier
            clf = RandomForestClassifier(n_estimators=50, max_depth=4, random_state=42)
            clf.fit(X_tr_s, b_tr)
            pred_prob_oof[exp][va] = clf.predict_proba(X_va_s)[:, 1] if len(clf.classes_) > 1 else 0.5

    # Routing decision: select expert with highest predicted positive advantage
    # If all predicted advantages <= 0, fallback to Stage 62
    routed_pred = y_s62.copy()
    selected_expert = ['stage62'] * len(y_true)
    is_active = np.zeros(len(y_true), dtype=bool)

    # Threshold for leaving Stage62
    THRESHOLD_ADV = 0.05

    for i in range(len(y_true)):
        best_exp = None
        best_score = THRESHOLD_ADV

        for exp in experts:
            # Score = P(U > 0) * E[U]
            p_win = pred_prob_oof[exp][i]
            e_adv = pred_adv_oof[exp][i]
            score = p_win * e_adv

            if score > best_score:
                best_score = score
                best_exp = exp

        if best_exp is not None:
            routed_pred[i] = df_exp.loc[i, f'y_{best_exp}']
            selected_expert[i] = best_exp
            is_active[i] = True

    sse_s62    = float(np.sum((y_true - y_s62)**2))
    sse_routed = float(np.sum((y_true - routed_pred)**2))
    delta_sse  = sse_routed - sse_s62
    active_cnt = int(np.sum(is_active))
    active_pct = active_cnt / len(y_true) * 100.0

    print(f"\n  Router Results (OOF, N=1180):")
    print(f"    Stage62 Baseline SSE: {sse_s62:.4f}")
    print(f"    Learned-to-Defer SSE: {sse_routed:.4f}")
    print(f"    Delta SSE:            {delta_sse:+.4f} (improvement = {-delta_sse:+.4f})")
    print(f"    Active selections:    {active_cnt} / {len(y_true)} ({active_pct:.1f}%)")
    print(f"    Expert distribution:  {pd.Series(selected_expert).value_counts().to_dict()}")

    out_df = pd.DataFrame({
        'canon_key': df_exp['canon_key'].values,
        'complex_id': df_exp['complex_id'].values,
        'fold': folds,
        'y_true': y_true,
        'y_s62': y_s62,
        'y_routed': routed_pred,
        'selected_expert': selected_expert,
        'is_active': is_active,
    })
    for exp in experts:
        out_df[f'pred_adv_{exp}'] = pred_adv_oof[exp]
        out_df[f'pred_prob_{exp}'] = pred_prob_oof[exp]

    out_path = "results/stage64/stage64_router_oof.csv"
    out_df.to_csv(out_path, index=False)
    print(f"  Saved router OOF predictions to {out_path}")

if __name__ == "__main__":
    main()

"""
Stage 70 - Script 50: Random Oracle Battery (20,000 Trials)
Evaluates 20,000 random oracle selection trials:
  - Compares Random Expert Selection (picking randomly among candidate experts per mutation)
  - Against Stage 70 Learned Stacking and Theoretical Inaccessible Oracle
Target: Stage 70 significantly outperforms random expert routing in >= 99.9% of trials.
Outputs:
  results/stage70/STAGE70_RANDOM_ORACLE.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 50: Random Oracle Battery (N = 20000) ===")
    np.random.seed(42)
    
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    y_true = df_oof['y_true'].values
    n = len(y_true)
    
    expert_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    P_matrix = df_oof[expert_cols].values # (N, num_experts)
    num_experts = P_matrix.shape[1]
    
    stack = np.load("results/stage70/stage70_stacking_models.npz", allow_pickle=True)
    oof_dict = stack['oof_predictions'].item()
    p_s70 = oof_dict['Stage70_Combined']
    
    sse_s70 = float(np.sum((y_true - p_s70)**2))
    
    # Pre-calculate theoretical oracle
    oracle_errors = np.abs(P_matrix - y_true[:, None])
    best_idx = np.argmin(oracle_errors, axis=1)
    p_oracle = P_matrix[np.arange(n), best_idx]
    sse_oracle = float(np.sum((y_true - p_oracle)**2))
    
    n_trials = 20000
    s70_beats_random = 0
    records = []
    
    # Batch evaluate random oracle trials
    batch_size = 500
    for b in range(0, n_trials, batch_size):
        cur_batch = min(batch_size, n_trials - b)
        # Random expert index for each sample in batch: (cur_batch, n)
        rand_idx = np.random.randint(0, num_experts, size=(cur_batch, n))
        
        for i in range(cur_batch):
            chosen = P_matrix[np.arange(n), rand_idx[i]]
            sse_rand = float(np.sum((y_true - chosen)**2))
            
            beats = (sse_s70 < sse_rand)
            if beats:
                s70_beats_random += 1
                
            if (b + i) < 1000 or (b + i) % 100 == 0:
                records.append({
                    'trial': b + i + 1,
                    'sse_random_oracle': sse_rand,
                    'sse_stage70': sse_s70,
                    'sse_theoretical_oracle': sse_oracle,
                    'stage70_beats_random': beats
                })
                
    pass_rate = (s70_beats_random / n_trials) * 100.0
    print(f"  Stage 70 beats Random Oracle: {s70_beats_random} / {n_trials} ({pass_rate:.2f}%)")
    print(f"  Target: >= 99.9% -> {'PASSED' if pass_rate >= 99.9 else 'CHECK'}")
    
    df_out = pd.DataFrame(records)
    out_csv = "results/stage70/STAGE70_RANDOM_ORACLE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()

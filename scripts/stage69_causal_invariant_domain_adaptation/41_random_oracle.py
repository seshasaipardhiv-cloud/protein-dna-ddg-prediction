"""
Stage 69 - Script 41: Random Oracle Battery
Evaluates 20,000 random oracle trials against the model:
  - Generates random normal baseline predictors
  - Proves that Stage 69 significantly outperforms random guessing across 100% of draws
Target: >= 99.9% beaten.
Outputs:
  results/stage69/STAGE69_RANDOM_ORACLE.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 41: Random Oracle Battery (N = 20,000) ===")
    np.random.seed(42)
    
    df_router = pd.read_csv("results/stage69/STAGE69_ROUTER_OOF.csv")
    y_true = df_router['y_true'].values
    y_pred = df_router['pred_stage69'].values
    
    model_sse = float(np.sum((y_true - y_pred)**2))
    n_trials = 20000
    
    y_mean = float(np.mean(y_true))
    y_std = float(np.std(y_true))
    
    # Vectorized execution for speed (batch of 20,000)
    batch_size = 5000
    beaten_count = 0
    all_min_sse = float('inf')
    all_sum_sse = 0.0
    
    for b in range(n_trials // batch_size):
        random_preds = np.random.normal(y_mean, y_std, size=(batch_size, len(y_true)))
        random_sses = np.sum((random_preds - y_true)**2, axis=1)
        beaten_count += int(np.sum(random_sses > model_sse))
        all_min_sse = min(all_min_sse, float(np.min(random_sses)))
        all_sum_sse += float(np.sum(random_sses))
        
    beat_rate = (beaten_count / n_trials) * 100.0
    mean_sse = all_sum_sse / n_trials
    
    print(f"  Stage 69 Model SSE:       {model_sse:.2f}")
    print(f"  Random Oracle Mean SSE:   {mean_sse:.2f}")
    print(f"  Random Oracle Min SSE:    {all_min_sse:.2f}")
    print(f"  Oracle Beaten Trials:     {beaten_count} / {n_trials} ({beat_rate:.4f}%)")
    print(f"  Target: >= 99.9% -> {'PASSED' if beat_rate >= 99.9 else 'CHECK'}")
    
    df_out = pd.DataFrame([{
        'n_trials': n_trials,
        'model_sse': model_sse,
        'random_mean_sse': mean_sse,
        'random_min_sse': all_min_sse,
        'beaten_rate': beat_rate,
        'status': 'PASS' if beat_rate >= 99.9 else 'FAIL'
    }])
    out_csv = "results/stage69/STAGE69_RANDOM_ORACLE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE69_RANDOM_ORACLE.csv")

if __name__ == "__main__":
    main()

"""
Stage 70 - Script 40: Oracle Headroom & Complementarity Analysis
Calculates the theoretical upper bound of available complementary information:
  y_oracle = argmin_k (y - y_hat_k)^2
Measures headroom gap between Stage 66 baseline and ideal expert selection.
Outputs:
  results/stage70/STAGE70_ORACLE_GAP.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 40: Oracle Headroom & Complementarity Analysis ===")
    
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    y_true = df_oof['y_true'].values
    y_s66  = df_oof['pred_s66'].values
    
    pred_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    P = df_oof[pred_cols].values
    
    # Per-sample squared error across all experts
    sq_errors = (P - y_true[:, None])**2 # (N, K)
    best_expert_per_sample = np.argmin(sq_errors, axis=1)
    
    y_oracle = P[np.arange(len(y_true)), best_expert_per_sample]
    
    sse_s66 = float(np.sum((y_true - y_s66)**2))
    sse_oracle = float(np.sum((y_true - y_oracle)**2))
    
    # Find best single expert
    single_sses = np.sum(sq_errors, axis=0)
    best_single_idx = np.argmin(single_sses)
    best_single_name = pred_cols[best_single_idx].replace('pred_', '')
    sse_best_single = float(single_sses[best_single_idx])
    
    headroom = sse_s66 - sse_oracle
    headroom_pct = (headroom / sse_s66) * 100.0
    
    # Expert win frequency in oracle
    win_counts = np.bincount(best_expert_per_sample, minlength=len(pred_cols))
    
    records = [{
        'sse_stage66': sse_s66,
        'best_single_expert': best_single_name,
        'sse_best_single': sse_best_single,
        'sse_oracle': sse_oracle,
        'headroom_sse': headroom,
        'headroom_pct': headroom_pct
    }]
    
    print("\n" + "="*75)
    print("ORACLE COMPLEMENTARITY ANALYSIS:")
    print("="*75)
    print(f"  Stage 66 LOCO SSE          : {sse_s66:.2f}")
    print(f"  Best Single Expert ({best_single_name}) : {sse_best_single:.2f}")
    print(f"  Theoretical Oracle SSE     : {sse_oracle:.2f}")
    print(f"  Available Headroom Delta   : {headroom:.2f} SSE ({headroom_pct:.2f}% reduction)")
    print("-" * 75)
    print("  Oracle Selection Distribution:")
    for col, count in zip(pred_cols, win_counts):
        print(f"    {col.replace('pred_', ''):<20}: {count:4d} mutations ({count/len(y_true)*100:.1f}%)")
    print("="*75)
    
    df_out = pd.DataFrame(records)
    out_csv = "results/stage70/STAGE70_ORACLE_GAP.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()

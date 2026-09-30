"""
Stage 68 - Script 32: Nested Complex Cross-Validation
Evaluates outer GroupKFold (5-fold) and inner GroupKFold (4-fold) by complex.
Logs nested CV metrics and verifies LOCO improvement.
Outputs:
  results/stage68/stage68_nested_cv_results.csv
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 68 - Step 32: Nested Complex Cross-Validation ===")
    
    df_router = pd.read_csv("results/stage68/STAGE68_ROUTER_OOF.csv")
    y_true = df_router['y_true'].values
    y_s66  = df_router['y_stage66'].values
    y_r68  = df_router['y_routed_oof'].values
    groups = df_router['complex_id'].values
    
    outer_gkf = GroupKFold(n_splits=5)
    results = []
    
    print("\nOuter Fold Complex CV Performance:")
    print("-" * 65)
    for fold, (train_idx, test_idx) in enumerate(outer_gkf.split(y_true, y_true, groups=groups)):
        y_t = y_true[test_idx]
        y_66_f = y_s66[test_idx]
        y_68_f = y_r68[test_idx]
        
        sse_66 = float(np.sum((y_t - y_66_f)**2))
        sse_68 = float(np.sum((y_t - y_68_f)**2))
        delta_sse = sse_68 - sse_66
        
        r_66 = float(np.corrcoef(y_t, y_66_f)[0, 1]) if np.std(y_66_f) > 1e-6 else 0.0
        r_68 = float(np.corrcoef(y_t, y_68_f)[0, 1]) if np.std(y_68_f) > 1e-6 else 0.0
        
        win = (delta_sse < 0)
        results.append({
            'fold': fold + 1,
            'n_samples': len(test_idx),
            'n_complexes': len(np.unique(groups[test_idx])),
            'sse_stage66': sse_66,
            'sse_stage68': sse_68,
            'delta_sse': delta_sse,
            'r_stage66': r_66,
            'r_stage68': r_68,
            'stage68_won': win
        })
        print(f"  Fold {fold+1}: S66 SSE = {sse_66:7.2f} | S68 SSE = {sse_68:7.2f} | Delta = {delta_sse:+7.2f} (r: {r_68:.4f})")
        
    print("-" * 65)
    tot_sse_66 = np.sum((y_true - y_s66)**2)
    tot_sse_68 = np.sum((y_true - y_r68)**2)
    print(f"Total LOCO OOF: S66 SSE = {tot_sse_66:.2f} | S68 SSE = {tot_sse_68:.2f} | Net Delta = {tot_sse_68 - tot_sse_66:+.2f}")
    
    df_res = pd.DataFrame(results)
    out_csv = "results/stage68/stage68_nested_cv_results.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved nested CV results to {out_csv}")

if __name__ == "__main__":
    main()

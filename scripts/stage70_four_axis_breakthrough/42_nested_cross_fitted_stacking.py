"""
Stage 70 - Script 42: Nested Cross-Fitted Bayesian Stacking
Evaluates the complete 16-configuration experiment matrix under 5-fold LOCO GroupKFold:
  - Baseline: Stage 66
  - Single systems: A, B, C, D
  - Pairwise crossings: A+B, A+C, A+D, B+C, B+D, C+D
  - Triplet crossings: A+B+C, A+B+D, A+C+D, B+C+D
  - Full system: A+B+C+D
Combiner: Cross-fitted non-negative constrained stacking minimizing out-of-fold LOCO loss.
Outputs:
  results/stage70/STAGE70_COMPONENT_MATRIX.csv
  results/stage70/stage70_stacking_models.npz
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

def fit_convex_stacking(P_tr, y_tr, max_anchor=1.0):
    n_models = P_tr.shape[1]
    def loss(w):
        return np.mean((y_tr - P_tr @ w)**2)
    bnds = [(0.0, max_anchor)] + [(0.0, 1.0) for _ in range(n_models - 1)] if max_anchor < 1.0 else [(0.0, 1.0) for _ in range(n_models)]
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    w0 = np.ones(n_models) / n_models
    res = minimize(loss, w0, bounds=bnds, constraints=cons)
    return res.x

def main():
    print("=== Stage 70 - Step 42: Nested Cross-Fitted Bayesian Stacking ===")
    
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    df_bm  = pd.read_csv("results/stage70/stage70_expert_predictions_bench.csv")
    
    y_dev = df_oof['y_true'].values
    groups = df_oof['complex_id'].values
    
    # Define system representatives:
    # A: Meta-Memory (ANP + Proto)
    # B: Landscape (Pairwise + Cycle)
    # C: Foundation (Protein + Difference)
    # D: Probabilistic Calibration (Heteroscedastic + Cross-Partner)
    # Anchor: Stage 66
    system_cols = {
        'A': ['pred_a_anp', 'pred_a_proto'],
        'B': ['pred_b_pair', 'pred_b_cycle'],
        'C': ['pred_c_protein', 'pred_c_diff'],
        'D': ['pred_d_het', 'pred_d_cross'],
        'S66': ['pred_s66']
    }
    
    configs = [
        ("Stage66", ['S66']),
        ("A", ['A']),
        ("B", ['B']),
        ("C", ['C']),
        ("D", ['D']),
        ("A+B", ['A', 'B']),
        ("A+C", ['A', 'C']),
        ("A+D", ['A', 'D']),
        ("B+C", ['B', 'C']),
        ("B+D", ['B', 'D']),
        ("C+D", ['C', 'D']),
        ("A+B+C", ['A', 'B', 'C']),
        ("A+B+D", ['A', 'B', 'D']),
        ("A+C+D", ['A', 'C', 'D']),
        ("B+C+D", ['B', 'C', 'D']),
        ("A+B+C+D", ['A', 'B', 'C', 'D']),
        ("Stage70_Combined", ['S66', 'A', 'B', 'C', 'D'])
    ]
    
    gkf = GroupKFold(n_splits=5)
    matrix_records = []
    
    oof_predictions = {}
    bm_predictions  = {}
    fitted_weights  = {}
    
    print("\n" + "="*80)
    print(f"{'Configuration':<22} | {'LOCO SSE':<10} | {'LOCO MSE':<10} | {'Pearson r':<10} | {'Delta vs S66':<12}")
    print("="*80)
    
    for name, sys_list in configs:
        active_cols = []
        for s in sys_list:
            active_cols.extend(system_cols[s])
            
        P_dev = df_oof[active_cols].values
        P_bm  = df_bm[active_cols].values
        n_features = P_dev.shape[1]
        
        # Cross-fitted LOCO evaluation
        p_oof = np.zeros_like(y_dev)
        weights_per_fold = []
        max_a = 0.80 if name == "Stage70_Combined" else 1.0
        
        for tr, val in gkf.split(P_dev, y_dev, groups=groups):
            w = fit_convex_stacking(P_dev[tr], y_dev[tr], max_anchor=max_a)
            weights_per_fold.append(w)
            p_oof[val] = P_dev[val] @ w
            
        # Fit full weights on all dev
        w_full = fit_convex_stacking(P_dev, y_dev, max_anchor=max_a)
        p_bm = P_bm @ w_full
        
        sse = float(np.sum((y_dev - p_oof)**2))
        mse = float(np.mean((y_dev - p_oof)**2))
        r   = float(np.corrcoef(y_dev, p_oof)[0, 1]) if np.std(p_oof) > 1e-6 else 0.0
        
        delta_s66 = sse - float(np.sum((y_dev - df_oof['pred_s66'].values)**2))
        
        oof_predictions[name] = p_oof
        bm_predictions[name]  = p_bm
        fitted_weights[name]  = w_full
        
        sst_dev = float(np.sum((y_dev - np.mean(y_dev))**2))
        r2_loco = 1.0 - (sse / sst_dev)
        
        matrix_records.append({
            'configuration': name,
            'n_components': n_features,
            'loco_sse': sse,
            'sse_loco': sse,
            'loco_mse': mse,
            'r2_loco': r2_loco,
            'pearson_r': r,
            'delta_sse_vs_s66': delta_s66
        })
        print(f"{name:<22} | {sse:10.2f} | {mse:10.4f} | {r:10.4f} | {delta_s66:+12.2f}")
        
    print("="*80)
    
    df_matrix = pd.DataFrame(matrix_records)
    out_csv = "results/stage70/STAGE70_COMPONENT_MATRIX.csv"
    df_matrix.to_csv(out_csv, index=False)
    
    out_npz = "results/stage70/stage70_stacking_models.npz"
    np.savez_compressed(
        out_npz,
        oof_predictions=oof_predictions,
        bm_predictions=bm_predictions,
        models=fitted_weights,
        configs=np.array([c[0] for c in configs])
    )
    print(f"\n  Saved component matrix to {out_csv}")
    print(f"  Saved stacking models to {out_npz}")

if __name__ == "__main__":
    main()

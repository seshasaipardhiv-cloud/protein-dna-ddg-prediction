"""
Stage 63 - Script 09: Build Cycle Constraints
Identifies closed mutation cycles A->B, B->C, A->C across the dataset,
evaluates thermodynamic path consistency: CYCLE_ERR = |(s_AB + s_BC) - s_AC|,
and maps cycle trust scores to each mutation node.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 09: Build Cycle Constraints ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    
    s_score = rank_df['s_ensemble_rank'].values
    mutations = np.asarray(nodes_df['mutation'])
    
    # Map each mutation operator to its mean latent score
    op_scores = {}
    for op, grp in nodes_df.groupby('mutation'):
        op_scores[op] = float(np.mean(s_score[grp.index.values]))
        
    ops = set(op_scores.keys())
    
    # Find all closed cycles
    cycles = []
    for op1 in ops:
        a, b = op1.split('->')
        for op2 in ops:
            c, d = op2.split('->')
            if b == c and a != d:
                direct_op = f"{a}->{d}"
                if direct_op in ops:
                    s_ab = op_scores[op1]
                    s_bc = op_scores[op2]
                    s_ac = op_scores[direct_op]
                    cycle_err = abs((s_ab + s_bc) - s_ac)
                    cycles.append({
                        'step_AB': op1,
                        'step_BC': op2,
                        'step_AC': direct_op,
                        's_AB': s_ab,
                        's_BC': s_bc,
                        's_AC': s_ac,
                        'cycle_error': float(cycle_err)
                    })
                    
    cycle_df = pd.DataFrame(cycles)
    print(f"Discovered {len(cycle_df)} closed thermodynamic mutation cycles")
    print(f"  Mean cycle error:   {cycle_df['cycle_error'].mean():.4f}")
    print(f"  Median cycle error: {cycle_df['cycle_error'].median():.4f}")
    
    # Map mean cycle error per mutation operator
    op_errs = {}
    for _, row in cycle_df.iterrows():
        for op in [row['step_AB'], row['step_BC'], row['step_AC']]:
            if op not in op_errs:
                op_errs[op] = []
            op_errs[op].append(row['cycle_error'])
            
    mean_op_err = {op: float(np.mean(errs)) for op, errs in op_errs.items()}
    global_mean_err = float(cycle_df['cycle_error'].mean())
    
    # Node level cycle error and cycle trust score
    node_cycle_err = np.array([mean_op_err.get(m, global_mean_err) for m in mutations])
    # Trust decays with high cycle error
    node_cycle_trust = np.exp(-node_cycle_err / (global_mean_err + 1e-4))
    
    out_cycle = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': mutations,
        'cycle_error': node_cycle_err,
        'cycle_trust': node_cycle_trust
    })
    
    out_path = "results/stage63/stage63_cycle_consistency.csv"
    out_cycle.to_csv(out_path, index=False)
    print(f"Saved node cycle consistency records to {out_path} ({out_cycle.shape})")

if __name__ == "__main__":
    main()

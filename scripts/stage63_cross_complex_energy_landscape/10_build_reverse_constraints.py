"""
Stage 63 - Script 10: Build Reverse Constraints
Identifies reciprocal mutations A->B and B->A, tests anti-symmetry s_AB approx -s_BA,
and records node-level reverse consistency diagnostics.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 10: Build Reverse Constraints ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    
    s_score = rank_df['s_ensemble_rank'].values
    mutations = np.asarray(nodes_df['mutation'])
    
    op_scores = {}
    for op, grp in nodes_df.groupby('mutation'):
        op_scores[op] = float(np.mean(s_score[grp.index.values]))
        
    ops = set(op_scores.keys())
    
    rev_pairs = []
    for op in ops:
        a, b = op.split('->')
        rev_op = f"{b}->{a}"
        if rev_op in ops and a < b:
            s_fwd = op_scores[op]
            s_rev = op_scores[rev_op]
            rev_err = abs(s_fwd + s_rev)
            rev_pairs.append({
                'fwd_op': op,
                'rev_op': rev_op,
                's_fwd': s_fwd,
                's_rev': s_rev,
                'reverse_error': float(rev_err)
            })
            
    rev_df = pd.DataFrame(rev_pairs)
    print(f"Evaluated {len(rev_df)} reciprocal mutation pairs")
    print(f"  Mean reverse error:   {rev_df['reverse_error'].mean():.4f}")
    print(f"  Median reverse error: {rev_df['reverse_error'].median():.4f}")
    anti_corr = float(np.corrcoef(rev_df['s_fwd'], -rev_df['s_rev'])[0, 1])
    print(f"  Anti-symmetry correlation: {anti_corr:.4f}")
    
    # Map node level reverse error
    op_rev_map = {}
    for _, row in rev_df.iterrows():
        op_rev_map[row['fwd_op']] = row['reverse_error']
        op_rev_map[row['rev_op']] = row['reverse_error']
        
    global_rev_err = float(rev_df['reverse_error'].mean())
    node_rev_err = np.array([op_rev_map.get(m, global_rev_err) for m in mutations])
    node_rev_trust = np.exp(-node_rev_err / (global_rev_err + 1e-4))
    
    out_rev = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': mutations,
        'reverse_error': node_rev_err,
        'reverse_trust': node_rev_trust
    })
    
    out_path = "results/stage63/stage63_reverse_consistency.csv"
    out_rev.to_csv(out_path, index=False)
    print(f"Saved node reverse consistency records to {out_path} ({out_rev.shape})")

if __name__ == "__main__":
    main()

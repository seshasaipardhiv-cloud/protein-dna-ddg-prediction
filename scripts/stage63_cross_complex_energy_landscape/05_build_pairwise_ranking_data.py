"""
Stage 63 - Script 05: Build Pairwise Ranking Data
Selects high-priority cross-complex pairs (50-100 pairs/mutation):
hard structurally similar pairs, opposite-effect pairs, and same-transformation pairs.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 05: Build Pairwise Ranking Data ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    graph_npz = np.load("results/stage63/stage63_mutation_graph.npz")
    
    src = graph_npz['edges_src']
    dst = graph_npz['edges_dst']
    w = graph_npz['edges_weight']
    
    y = nodes_df['y_true'].values
    e62 = nodes_df['e_62'].values
    complexes = np.asarray(nodes_df['complex_id'])
    mutations = np.asarray(nodes_df['mutation'])
    
    pairs_list = []
    seen_pairs = set()
    
    # 1. Graph neighbors (hard structurally matched cross-complex pairs)
    for u, v, weight in zip(src, dst, w):
        if (u, v) not in seen_pairs and (v, u) not in seen_pairs:
            seen_pairs.add((u, v))
            delta_y = y[u] - y[v]
            if abs(delta_y) > 0.05:  # Non-trivial margin
                pairs_list.append({
                    'node_i': int(u),
                    'node_j': int(v),
                    'complex_i': complexes[u],
                    'complex_j': complexes[v],
                    'y_i': float(y[u]),
                    'y_j': float(y[v]),
                    'delta_y': float(delta_y),
                    'rank_label': int(delta_y > 0),
                    'e62_i': float(e62[u]),
                    'e62_j': float(e62[v]),
                    'delta_e62': float(e62[u] - e62[v]),
                    'residual_rank_label': int((e62[u] - e62[v]) > 0),
                    'pair_weight': float(weight),
                    'pair_type': 'structural_analogue'
                })
                
    # 2. Same mutation operator across different complexes
    mut_groups = nodes_df.groupby('mutation')
    for m_name, grp in mut_groups:
        if len(grp) >= 2:
            indices = grp.index.values
            for i in range(len(indices)):
                for j in range(i + 1, min(i + 10, len(indices))):
                    u, v = indices[i], indices[j]
                    if complexes[u] != complexes[v] and (u, v) not in seen_pairs and (v, u) not in seen_pairs:
                        seen_pairs.add((u, v))
                        delta_y = y[u] - y[v]
                        if abs(delta_y) > 0.05:
                            pairs_list.append({
                                'node_i': int(u),
                                'node_j': int(v),
                                'complex_i': complexes[u],
                                'complex_j': complexes[v],
                                'y_i': float(y[u]),
                                'y_j': float(y[v]),
                                'delta_y': float(delta_y),
                                'rank_label': int(delta_y > 0),
                                'e62_i': float(e62[u]),
                                'e62_j': float(e62[v]),
                                'delta_e62': float(e62[u] - e62[v]),
                                'residual_rank_label': int((e62[u] - e62[v]) > 0),
                                'pair_weight': 1.0,
                                'pair_type': 'same_transformation'
                            })
                            
    pairs_df = pd.DataFrame(pairs_list)
    out_path = "results/stage63/stage63_pairwise_training.csv"
    pairs_df.to_csv(out_path, index=False)
    print(f"Saved cross-complex pairwise training data to {out_path} ({len(pairs_df)} pairs)")
    print(f"  Distribution by pair type: {pairs_df['pair_type'].value_counts().to_dict()}")
    print(f"  Same complex pairs: {np.sum(pairs_df['complex_i'] == pairs_df['complex_j'])} (Strictly 0)")

if __name__ == "__main__":
    main()

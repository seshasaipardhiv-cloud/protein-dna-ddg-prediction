"""
Stage 68 - Script 47: Mutation Evidence Graph Analysis
Analyzes topological properties, edge densities, and mixture weights
of the multi-relational mutation evidence graph.
Outputs:
  results/stage68/STAGE68_EVIDENCE_GRAPH_RESULTS.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 47: Mutation Evidence Graph Analysis ===")
    
    gmp = np.load("results/stage68/stage68_graph_message_passing.npz")
    ev = np.load("results/stage68/stage68_mutation_evidence_graph.npz")
    
    edge_names = list(gmp['edge_names'])
    edge_weights = gmp['edge_weights']
    
    records = []
    print("\nEvidence Graph Channels & Properties:")
    print("-" * 75)
    for name, w in zip(edge_names, edge_weights):
        A_dev = ev[f"{name}_dev"]
        A_bm  = ev[f"{name}_bm"]
        
        density_dev = float(np.mean(A_dev > 1e-4)) * 100.0
        density_bm  = float(np.mean(A_bm > 1e-4)) * 100.0
        mean_deg_dev = float(np.mean(np.sum(A_dev > 1e-4, axis=1)))
        
        records.append({
            'edge_channel': name,
            'mixture_weight': float(w),
            'dev_edge_density_pct': density_dev,
            'bm_edge_density_pct': density_bm,
            'mean_degree_dev': mean_deg_dev
        })
        print(f"  {name:<12s} | Weight: {w:+7.4f} | Dev Density: {density_dev:5.2f}% | BM Density: {density_bm:5.2f}% | Mean Deg: {mean_deg_dev:6.1f}")
    print("-" * 75)
    
    df_out = pd.DataFrame(records)
    out_csv = "results/stage68/STAGE68_EVIDENCE_GRAPH_RESULTS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved to {out_csv}")

if __name__ == "__main__":
    main()

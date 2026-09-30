"""
Stage 19 - Step 06: Compute Multi-Type Graph Edits (ΔG = G_MUT - G_WT)
======================================================================
Per Stage 19 Sections 8 & 9:
Computes explicit graph-edit representations:
  1. Chemistry edits (16-dim): Δnode, |Δnode|
  2. Structural edits (8-dim): Δvolume, ΔSASA, RMSD, displacement ratio
  3. Interaction edits (21-dim): Δedges across 7 relations, gained, lost
  4. Topological edits (7-dim): Δdegree, Δinterface_degree, degree ratios
Total graph-edit vector dimension = 52.
Saves arrays for Train, Bench, and Filtered pools.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def compute_edits_from_graphs(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    wt_nodes = data['wt_nodes']        # [N, 16]
    mut_nodes = data['mut_nodes']      # [N, 16]
    rel_wt = data['rel_edges_wt']      # [N, 7]
    rel_mut = data['rel_edges_mut']    # [N, 7]

    n_samples = len(wt_nodes)
    
    # 1. Chemistry edits
    delta_nodes = mut_nodes - wt_nodes
    abs_delta_nodes = np.abs(delta_nodes)
    chem_edits = np.concatenate([delta_nodes[:, :8], abs_delta_nodes[:, :8]], axis=1) # 16-dim

    # 2. Structural edits (volume, SASA, polarity, flex deltas and ratios)
    d_vol = delta_nodes[:, 0:1]
    d_sasa = delta_nodes[:, 11:12]
    d_flex = delta_nodes[:, 10:11]
    rmsd = np.sqrt(np.maximum(0.0, d_vol ** 2 / 1000.0 + d_sasa ** 2 / 500.0))
    vol_ratio = (mut_nodes[:, 0:1] + 1e-4) / (wt_nodes[:, 0:1] + 1e-4)
    sasa_ratio = (mut_nodes[:, 11:12] + 1e-4) / (wt_nodes[:, 11:12] + 1e-4)
    struct_edits = np.concatenate([d_vol, np.abs(d_vol), d_sasa, np.abs(d_sasa), d_flex, rmsd, vol_ratio, sasa_ratio], axis=1) # 8-dim

    # 3. Interaction edits across 7 relations
    delta_edges = rel_mut - rel_wt # [N, 7]
    edges_gained = np.maximum(0.0, delta_edges) # [N, 7]
    edges_lost = np.maximum(0.0, -delta_edges) # [N, 7]
    inter_edits = np.concatenate([delta_edges, edges_gained, edges_lost], axis=1) # 21-dim

    # 4. Topological edits
    tot_deg_wt = np.sum(rel_wt, axis=1, keepdims=True)
    tot_deg_mut = np.sum(rel_mut, axis=1, keepdims=True)
    d_tot_deg = tot_deg_mut - tot_deg_wt
    deg_ratio = (tot_deg_mut + 1e-4) / (tot_deg_wt + 1e-4)
    inter_deg_wt = rel_wt[:, 2:3]
    inter_deg_mut = rel_mut[:, 2:3]
    d_inter_deg = inter_deg_mut - inter_deg_wt
    inter_ratio = (inter_deg_mut + 1e-4) / (inter_deg_wt + 1e-4)
    abs_d_deg = np.abs(d_tot_deg)
    topo_edits = np.concatenate([d_tot_deg, abs_d_deg, deg_ratio, d_inter_deg, np.abs(d_inter_deg), inter_ratio, d_tot_deg / (tot_deg_wt + 1.0)], axis=1) # 7-dim

    # Concatenate all 4 edit types: 16 + 8 + 21 + 7 = 52-dim
    X_edits = np.concatenate([chem_edits, struct_edits, inter_edits, topo_edits], axis=1).astype(np.float32)
    X_edits = np.nan_to_num(X_edits, nan=0.0, posinf=0.0, neginf=0.0)
    return X_edits


def main():
    print("=" * 80)
    print("STAGE 19 - STEP 06: COMPUTE MULTI-TYPE GRAPH EDITS")
    print("=" * 80)

    print("Computing graph edits for Train (N=850)...")
    X_train = compute_edits_from_graphs("data/stage19/wt_mut_graphs_train.npz")
    np.savez_compressed("data/stage19/graph_edits_train.npz", X_edits=X_train)

    print("Computing graph edits for Bench (N=976)...")
    X_bench = compute_edits_from_graphs("data/stage19/wt_mut_graphs_bench.npz")
    np.savez_compressed("data/stage19/graph_edits_bench.npz", X_edits=X_bench)

    print("Computing graph edits for Filtered Pretrain (N=2,263)...")
    X_filt = compute_edits_from_graphs("data/stage19/wt_mut_graphs_filt.npz")
    np.savez_compressed("data/stage19/graph_edits_filt.npz", X_edits=X_filt)

    # Save CSV artifact for interpretability (Section 48)
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_edits = pd.DataFrame({
        "mutation_id": df_bench.get('canonical_mutation_key', df_bench.index),
        "chem_edit_norm": np.linalg.norm(X_bench[:, :16], axis=1),
        "struct_edit_norm": np.linalg.norm(X_bench[:, 16:24], axis=1),
        "inter_edit_norm": np.linalg.norm(X_bench[:, 24:45], axis=1),
        "topo_edit_norm": np.linalg.norm(X_bench[:, 45:52], axis=1),
        "total_graph_edit_magnitude": np.linalg.norm(X_bench, axis=1)
    })
    df_edits.to_csv("results/stage19/stage19_graph_edits.csv", index=False)

    summary = {
        "edit_feature_dim": int(X_train.shape[1]),
        "chemistry_dim": 16,
        "structural_dim": 8,
        "interaction_dim": 21,
        "topological_dim": 7,
        "train_mean_edit_norm": float(np.mean(np.linalg.norm(X_train, axis=1))),
        "bench_mean_edit_norm": float(np.mean(np.linalg.norm(X_bench, axis=1))),
        "status": "GRAPH_EDITS_COMPUTED"
    }

    out_path = "results/stage19/graph_edits_summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nGraph edits computed (dim={X_train.shape[1]}). Summary: {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

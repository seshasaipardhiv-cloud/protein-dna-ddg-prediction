"""
Multi-Scale 3D Graph Extraction Engine (Radii: 5A, 10A, 15A).
Extracts concentric spatial subgraphs around the mutation site and generates
multi-scale equivariant graph representations:
  z_wt^(r), z_mut^(r), z_delta^(r), z_absdelta^(r) for r in {5.0, 10.0, 15.0} A.
Saves representations to results/final_benchmark/multiscale_graph_embeddings.npz.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.egnn import ProteinDNAEGNN

def extract_subgraph(g, radius=10.0):
    """
    Extracts a subgraph within a spatial radius of the target mutation site.
    """
    coords = g['x']
    h = g['h']
    edge_index = g['edge_index']
    edge_attr = g['edge_attr']
    edge_type = g['edge_type']

    is_target = h[:, 7] > 0.5
    if is_target.sum() > 0:
        center = coords[is_target].mean(dim=0, keepdim=True)
    else:
        center = coords.mean(dim=0, keepdim=True)

    dists = torch.norm(coords - center, dim=-1)
    node_mask = dists <= radius

    if node_mask.sum() == 0:
        node_mask = torch.ones_like(dists, dtype=torch.bool)

    node_indices = torch.where(node_mask)[0]
    # Mapping from old index to new index
    old_to_new = {int(old_idx): new_idx for new_idx, old_idx in enumerate(node_indices)}

    new_h = h[node_indices]
    new_coords = coords[node_indices]

    # Filter edges
    if edge_index.shape[1] > 0:
        src = edge_index[0]
        dst = edge_index[1]
        edge_mask = node_mask[src] & node_mask[dst]

        new_src = torch.tensor([old_to_new[int(s)] for s in src[edge_mask]], dtype=torch.long)
        new_dst = torch.tensor([old_to_new[int(d)] for d in dst[edge_mask]], dtype=torch.long)
        new_edge_index = torch.stack([new_src, new_dst], dim=0) if len(new_src) > 0 else torch.zeros((2, 0), dtype=torch.long)
        new_edge_attr = edge_attr[edge_mask] if len(new_src) > 0 else torch.zeros((0, edge_attr.shape[1]), dtype=torch.float32)
        new_edge_type = edge_type[edge_mask] if len(new_src) > 0 else torch.zeros((0,), dtype=torch.long)
    else:
        new_edge_index = torch.zeros((2, 0), dtype=torch.long)
        new_edge_attr = torch.zeros((0, edge_attr.shape[1]), dtype=torch.float32)
        new_edge_type = torch.zeros((0,), dtype=torch.long)

    return {
        'x': new_coords,
        'h': new_h,
        'edge_index': new_edge_index,
        'edge_attr': new_edge_attr,
        'edge_type': new_edge_type
    }

def extract_all_multiscale_embeddings():
    print("================================================================================")
    print("STEP 3: EXTRACTING MULTI-SCALE 3D GRAPH EMBEDDINGS (5A, 10A, 15A)")
    print("================================================================================")

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    graphs_dir = "data/processed/graphs"
    out_npz = "results/final_benchmark/multiscale_graph_embeddings.npz"

    df_map = pd.read_csv(mapping_csv)
    entry_ids = df_map['Entry_ID'].tolist()
    print(f"Total entries: {len(entry_ids)}")

    # Initialize shared-weight Siamese EGNN encoder
    model = ProteinDNAEGNN(in_node_dim=10, edge_dim=2, hidden_dim=64, num_layers=3, embedding_dim=64)
    model.eval()

    radii = [5.0, 10.0, 15.0]
    embeddings_dict = {}

    all_z_delta_5A = []
    all_z_delta_10A = []
    all_z_delta_15A = []
    all_z_absdelta_10A = []
    all_z_wt_10A = []
    all_z_mut_10A = []

    with torch.no_grad():
        for idx, eid in enumerate(entry_ids):
            if (idx + 1) % 200 == 0 or idx == len(entry_ids) - 1:
                print(f"  Processed {idx + 1}/{len(entry_ids)} graphs...")

            graph_path = os.path.join(graphs_dir, f"{eid}_graph.pt")
            g = torch.load(graph_path, weights_only=False)
            wt_raw = g['wt']
            mut_raw = g['mut']

            # Radius 5A
            wt_5 = extract_subgraph(wt_raw, radius=5.0)
            mut_5 = extract_subgraph(mut_raw, radius=5.0)
            z_wt_5 = model.encode_graph(wt_5).numpy().squeeze(0)
            z_mut_5 = model.encode_graph(mut_5).numpy().squeeze(0)
            z_delta_5 = z_mut_5 - z_wt_5
            all_z_delta_5A.append(z_delta_5)

            # Radius 10A
            wt_10 = extract_subgraph(wt_raw, radius=10.0)
            mut_10 = extract_subgraph(mut_raw, radius=10.0)
            z_wt_10 = model.encode_graph(wt_10).numpy().squeeze(0)
            z_mut_10 = model.encode_graph(mut_10).numpy().squeeze(0)
            z_delta_10 = z_mut_10 - z_wt_10
            z_abs_10 = np.abs(z_delta_10)
            all_z_delta_10A.append(z_delta_10)
            all_z_absdelta_10A.append(z_abs_10)
            all_z_wt_10A.append(z_wt_10)
            all_z_mut_10A.append(z_mut_10)

            # Radius 15A
            wt_15 = extract_subgraph(wt_raw, radius=15.0)
            mut_15 = extract_subgraph(mut_raw, radius=15.0)
            z_wt_15 = model.encode_graph(wt_15).numpy().squeeze(0)
            z_mut_15 = model.encode_graph(mut_15).numpy().squeeze(0)
            z_delta_15 = z_mut_15 - z_wt_15
            all_z_delta_15A.append(z_delta_15)

    all_z_delta_5A = np.array(all_z_delta_5A)
    all_z_delta_10A = np.array(all_z_delta_10A)
    all_z_delta_15A = np.array(all_z_delta_15A)
    all_z_absdelta_10A = np.array(all_z_absdelta_10A)
    all_z_wt_10A = np.array(all_z_wt_10A)
    all_z_mut_10A = np.array(all_z_mut_10A)

    # Combined multi-scale structural embedding
    # [z_delta_5A (64), z_delta_10A (64), z_delta_15A (64), z_abs_10A (64), z_wt_10A (64), z_mut_10A (64)] -> 384 dim
    z_multiscale = np.hstack([
        all_z_delta_5A,
        all_z_delta_10A,
        all_z_delta_15A,
        all_z_absdelta_10A,
        all_z_wt_10A,
        all_z_mut_10A
    ])

    print(f"Multi-scale structural embedding shape: {z_multiscale.shape}")

    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(
        out_npz,
        entry_ids=np.array(entry_ids),
        z_delta_5A=all_z_delta_5A,
        z_delta_10A=all_z_delta_10A,
        z_delta_15A=all_z_delta_15A,
        z_absdelta_10A=all_z_absdelta_10A,
        z_wt_10A=all_z_wt_10A,
        z_mut_10A=all_z_mut_10A,
        z_multiscale=z_multiscale
    )
    print(f"  [SAVED] {out_npz}")
    print("Multi-scale 3D graph extraction completed successfully!\n")

if __name__ == '__main__':
    extract_all_multiscale_embeddings()

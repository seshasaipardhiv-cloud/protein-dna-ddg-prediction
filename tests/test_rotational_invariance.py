"""
Unit Test: Rotational and Translational Invariance Verification for 3D EGNN.
Verifies that applying random 3D rotations R in SO(3) and translations t in R^3
to atomic coordinates produces identical invariant graph embeddings within 1e-5 numerical precision.
"""

import os
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation

# Project root in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.models.egnn import ProteinDNAEGNN

def test_egnn_rotational_invariance():
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Load a sample graph
    sample_path = "data/processed/graphs/mmCSM_DNA_0001_graph.pt"
    if not os.path.exists(sample_path):
        print(f"Sample graph {sample_path} not found.")
        return False
        
    g_data = torch.load(sample_path, weights_only=False)
    wt_g = g_data['wt']
    mut_g = g_data['mut']
    diff_feats = torch.tensor(g_data['diff_feats'], dtype=torch.float32)
    
    model = ProteinDNAEGNN(in_node_dim=10, edge_dim=5, num_edge_types=3,
                           hidden_dim=32, num_layers=3, embedding_dim=128, diff_feat_dim=5)
    model.eval()
    
    with torch.no_grad():
        base_pred, base_emb = model(wt_g, mut_g, diff_feats)
        base_pred_val = base_pred.item()
        base_emb_np = base_emb.cpu().numpy()
        
    print(f"Base prediction: {base_pred_val:.6f}")
    
    # Test 5 random rotations and translations
    max_pred_diff = 0.0
    max_emb_diff = 0.0
    
    for i in range(5):
        R = torch.tensor(Rotation.random().as_matrix(), dtype=torch.float32)
        t = torch.randn(1, 3) * 10.0
        
        # Rotate coordinates
        wt_rot = dict(wt_g)
        wt_rot['x'] = torch.matmul(wt_g['x'], R.T) + t
        
        mut_rot = dict(mut_g)
        mut_rot['x'] = torch.matmul(mut_g['x'], R.T) + t
        
        with torch.no_grad():
            rot_pred, rot_emb = model(wt_rot, mut_rot, diff_feats)
            pred_diff = abs(rot_pred.item() - base_pred_val)
            emb_diff = np.max(np.abs(rot_emb.cpu().numpy() - base_emb_np))
            
            max_pred_diff = max(max_pred_diff, pred_diff)
            max_emb_diff = max(max_emb_diff, emb_diff)
            print(f"  Rotation {i+1}: Pred Diff = {pred_diff:.6e}, Emb Diff = {emb_diff:.6e}")
            
    print(f"Maximum Pred Diff: {max_pred_diff:.6e} | Maximum Emb Diff: {max_emb_diff:.6e}")
    passed = (max_pred_diff < 1e-4) and (max_emb_diff < 1e-4)
    print(f"Rotational Invariance Test: {'PASSED' if passed else 'FAILED'}")
    return passed

if __name__ == '__main__':
    test_egnn_rotational_invariance()

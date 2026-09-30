"""
Phase 4: 3D Equivariant Graph Neural Network (EGNN) for Macromolecular Complexes.
Implements rotation- and translation-equivariant message passing in pure PyTorch:
  - Preserves E(3) equivariance for atomic coordinates and E(3) invariance for node representations
  - Relational edge embeddings differentiating Protein-Protein, Protein-DNA, and DNA-DNA contacts
  - Dual Siamese encoding: h_diff = EGNN(G_mut) - EGNN(G_wt)
  - Predicts mutation delta DeltaDeltaG
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class EGNNLayer(nn.Module):
    """
    Equivariant Graph Neural Network Layer (Satorras et al., ICML 2021).
    Preserves exact E(3) rotational/translational invariance for node features
    and E(3) equivariance for atomic coordinates.
    """
    def __init__(self, node_dim, edge_dim=2, num_edge_types=3, hidden_dim=64):
        super(EGNNLayer, self).__init__()
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        
        # Edge relation type embedding (PP=0, PD=1, DD=2)
        self.rel_embed = nn.Embedding(num_edge_types, 8)
        
        # Edge message function: phi_e(h_i, h_j, dist^2, inv_edge_attr, rel_embed)
        # Note: only invariant scalar edge attributes (distance, interface flag) are used
        in_edge = 2 * node_dim + 1 + edge_dim + 8
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_edge, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        
        # Coordinate update function: phi_x(m_ij) -> scalar weight
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
        # Coordinate clamp/scale
        nn.init.xavier_uniform_(self.coord_mlp[-1].weight, gain=0.001)
        
        # Node update function: phi_h(h_i, sum_m_ij)
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, node_dim)
        )
        
    def forward(self, h, x, edge_index, edge_attr, edge_type):
        """
        h: (N, node_dim)
        x: (N, 3)
        edge_index: (2, E)
        edge_attr: (E, edge_dim)
        edge_type: (E,)
        """
        src, dst = edge_index[0], edge_index[1]
        
        # 1. Coordinate distances (strictly invariant)
        coord_diff = x[src] - x[dst]  # (E, 3)
        d2 = torch.sum(coord_diff ** 2, dim=-1, keepdim=True)  # (E, 1)
        
        # 2. Relation type embedding
        rel_emb = self.rel_embed(edge_type)  # (E, 8)
        
        # 3. Invariant edge attributes extraction (distance d_ij and is_interface flag)
        if edge_attr.shape[-1] >= 5:
            inv_edge_attr = edge_attr[:, [0, 4]]
        elif edge_attr.shape[-1] == 2:
            inv_edge_attr = edge_attr
        else:
            inv_edge_attr = edge_attr[:, :self.edge_dim]
            
        # Message passing with strictly invariant inputs
        edge_input = torch.cat([h[src], h[dst], d2, inv_edge_attr, rel_emb], dim=-1)
        m_ij = self.edge_mlp(edge_input)  # (E, hidden_dim)
        
        # 4. Equivariant coordinate update
        weights = self.coord_mlp(m_ij)  # (E, 1)
        # Scale displacement: R * coord_diff * weights = R * coord_delta
        coord_delta = coord_diff * weights
        
        # Aggregate coordinate updates onto nodes
        x_out = x.clone()
        x_out.index_add_(0, src, coord_delta)
        
        # 5. Invariant node update
        m_i = torch.zeros((h.shape[0], self.hidden_dim), device=h.device, dtype=h.dtype)
        m_i.index_add_(0, dst, m_ij)
        
        node_input = torch.cat([h, m_i], dim=-1)
        h_out = h + self.node_mlp(node_input)  # Residual connection
        
        return h_out, x_out

class ProteinDNAEGNN(nn.Module):
    """
    Complete 3D Equivariant Graph Architecture for Protein-DNA Complexes.
    """
    def __init__(self, in_node_dim=10, edge_dim=2, num_edge_types=3,
                 hidden_dim=64, num_layers=3, embedding_dim=128, diff_feat_dim=5, dropout=0.2):
        super(ProteinDNAEGNN, self).__init__()
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.edge_dim = 2  # Invariant edge attributes: [distance, is_interface]
        
        # Initial node projection
        self.node_embed = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Message passing layers
        self.layers = nn.ModuleList([
            EGNNLayer(node_dim=hidden_dim, edge_dim=2,
                      num_edge_types=num_edge_types, hidden_dim=hidden_dim)
            for _ in range(num_layers)
        ])
        
        # Graph pooling & readout projection
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        
        # Final prediction head combining WT, Mut, Difference, and explicit diff features
        in_head = embedding_dim * 3 + diff_feat_dim
        self.head = nn.Sequential(
            nn.Linear(in_head, 64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1)
        )
        
    def encode_graph(self, g):
        """
        Encodes a single graph (WT or Mutant) into an invariant graph embedding vector.
        g: dict with 'h', 'x', 'edge_index', 'edge_attr', 'edge_type'
        """
        h = self.node_embed(g['h'])
        x = g['x']
        
        for layer in self.layers:
            h, x = layer(h, x, g['edge_index'], g['edge_attr'], g['edge_type'])
            
        # Target-focused pooling:
        if 'batch_idx' in g:
            b_size = g['batch_size']
            b_idx = g['batch_idx']
            tgt_mask = (g['h'][:, 7] > 0.5).unsqueeze(-1).float()
            
            h_tgt = torch.zeros((b_size, self.hidden_dim), device=h.device)
            tgt_counts = torch.zeros((b_size, 1), device=h.device)
            h_tgt.index_add_(0, b_idx, h * tgt_mask)
            tgt_counts.index_add_(0, b_idx, tgt_mask)
            h_tgt = h_tgt / torch.clamp(tgt_counts, min=1.0)
            
            h_mean = torch.zeros((b_size, self.hidden_dim), device=h.device)
            node_counts = torch.zeros((b_size, 1), device=h.device)
            h_mean.index_add_(0, b_idx, h)
            node_counts.index_add_(0, b_idx, torch.ones_like(tgt_mask))
            h_mean = h_mean / torch.clamp(node_counts, min=1.0)
            
            h_pool = torch.cat([h_tgt, h_mean], dim=-1)
            return self.readout(h_pool)
        else:
            tgt_mask = (g['h'][:, 7] > 0.5).unsqueeze(-1)
            if tgt_mask.sum() > 0:
                h_tgt = (h * tgt_mask).sum(dim=0, keepdim=True) / (tgt_mask.sum() + 1e-6)
            else:
                h_tgt = h.mean(dim=0, keepdim=True)
                
            h_mean = h.mean(dim=0, keepdim=True)
            h_pool = torch.cat([h_tgt, h_mean], dim=-1)  # (1, hidden_dim * 2)
            
            return self.readout(h_pool)  # (1, embedding_dim)

    def forward(self, wt_graph, mut_graph, diff_feats):
        """
        Dual Siamese encoding.
        """
        wt_emb = self.encode_graph(wt_graph)    # (1, embedding_dim)
        mut_emb = self.encode_graph(mut_graph)  # (1, embedding_dim)
        
        delta_emb = mut_emb - wt_emb            # (1, embedding_dim)
        
        # Combine: [delta_emb, wt_emb, mut_emb, diff_feats]
        if diff_feats.dim() == 1:
            diff_feats = diff_feats.unsqueeze(0)
            
        joint = torch.cat([delta_emb, wt_emb, mut_emb, diff_feats], dim=-1)
        pred = self.head(joint)
        return pred.squeeze(-1), delta_emb

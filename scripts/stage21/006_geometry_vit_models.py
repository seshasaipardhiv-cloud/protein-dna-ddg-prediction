"""
006_geometry_vit_models.py
Stage 21 Script 006: Geometry-Aware Structure Vision Transformer Architecture

Implements:
1. GeometryAwareViT:
   - Integrates 3D structural tokens, P2 invariant radial positional embeddings, and
     per-layer relative geometric structural attention bias.
   - Configurations:
     * G0: Standard Stage 20 ViT (no relative geometric bias)
     * G1: ViT + pairwise distance bias (binned + continuous RBF)
     * G2: ViT + distance + sequence separation bias
     * G3: ViT + distance + structural role relation bias
     * G4: Full geometry-aware ViT (distance + sequence + role bias)
   - Structural Output Heads:
     * V0: Local 8A internal deformation only (Head 1)
     * V1: Deformation + Ca displacement (Head 1 + Head 2)
     * V2: Deformation + Contact remodeling probabilities (Head 1 + Head 3 + Head 4)
     * V3: Unified multi-task structural model (Heads 1, 2, 3, 4)
   - Parameter Scales:
     * G-A (Small-A): embed_dim=128, n_heads=4, n_blocks=4 (~595k params)
     * G-B: embed_dim=160, n_heads=5, n_blocks=5 (~980k params)

Outputs:
- reports/stage21_geometry_vit.md
- reports/stage21_relative_attention.md
"""

import math
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent))
import importlib
rel_attn_mod = importlib.import_module("004_relative_distance_attention")
GeometryTransformerBlock = rel_attn_mod.GeometryTransformerBlock
LearnedGeometricBias = rel_attn_mod.LearnedGeometricBias

class GeometryAwareViT(nn.Module):
    """
    Geometry-Aware Vision Transformer for Protein-DNA Interface Perturbations.
    Operates on a sequence of mutation-centered structural tokens augmented by
    learned 3D pairwise relative structural biases.
    """
    def __init__(
        self,
        embed_dim=128,
        n_heads=4,
        n_blocks=4,
        mlp_ratio=2,
        dropout=0.1,
        geom_config='G4',
        model_config='V3',
        scale='G-A',
        max_len=128,
        feat_dim=16
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.n_blocks = n_blocks
        self.geom_config = geom_config
        self.model_config = model_config
        self.scale = scale
        self.max_len = max_len

        # 1. Input Projections
        self.feat_proj = nn.Linear(feat_dim, embed_dim)
        self.subtype_emb = nn.Embedding(24, embed_dim) # 20 amino acids + 4 nucleotides
        self.pos_emb = nn.Embedding(max_len, embed_dim)

        # Invariant radial distance MLP + role embedding
        self.dist_mlp = nn.Sequential(
            nn.Linear(1, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim)
        )
        self.role_emb = nn.Embedding(6, embed_dim)

        self.input_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        # 2. Learned Geometric Structural Bias Module
        self.geom_bias_module = LearnedGeometricBias(n_heads=n_heads, geom_config=geom_config)

        # 3. Geometry-Aware Transformer Blocks
        self.blocks = nn.ModuleList([
            GeometryTransformerBlock(embed_dim, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.final_norm = nn.LayerNorm(embed_dim)

        # 4. Multi-Task Readout Heads
        # Head 1: 8A Internal Deformation (Continuous Regression)
        self.head_deform = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1)
        )

        # Head 2: Ca Displacement (Continuous Regression)
        if model_config in ['V1', 'V3']:
            self.head_ca = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, 1)
            )

        # Head 3 & 4: Contact Loss and Contact Gain Probabilities (Classification)
        if model_config in ['V2', 'V3']:
            self.head_loss = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, 1)
            )
            self.head_gain = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, 1)
            )

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        features,
        subtypes,
        roles,
        radial_distances,
        dist_matrix=None,
        dist_bins=None,
        seq_bins=None,
        pair_roles=None,
        key_padding_mask=None,
        return_attention=False
    ):
        # features: (B, L, feat_dim)
        # subtypes, roles: (B, L) int64
        # radial_distances: (B, L) float32
        # dist_matrix: (B, L, L) float32
        # dist_bins, seq_bins, pair_roles: (B, L, L) int64
        B, L, _ = features.shape

        # 1. Compute Input Embeddings
        h = self.feat_proj(features) + self.subtype_emb(subtypes)
        seq_idx = torch.arange(L, device=features.device).unsqueeze(0).expand(B, L)
        h = h + self.pos_emb(seq_idx)

        # Invariant radial distance and role embeddings
        d_expand = radial_distances.unsqueeze(-1) # (B, L, 1)
        h = h + self.dist_mlp(d_expand) + self.role_emb(roles)

        h = self.input_norm(h)
        h = self.dropout(h)

        # 2. Compute Relative Geometric Attention Bias
        if self.geom_config != 'G0' and dist_matrix is not None:
            geom_bias = self.geom_bias_module(dist_matrix, dist_bins, seq_bins, pair_roles)
        else:
            geom_bias = None

        # 3. Transformer Forward Pass
        all_attns = []
        for blk in self.blocks:
            h, attn_w = blk(h, geom_bias=geom_bias, key_padding_mask=key_padding_mask)
            if return_attention:
                all_attns.append(attn_w)

        h = self.final_norm(h)

        # 4. Readout Aggregation
        # Token 0 is [CLS] aggregator; Token 1 is [MUT] mutation token
        cls_token = h[:, 0, :] # (B, embed_dim)
        mut_token = h[:, 1, :] # (B, embed_dim)
        pooled = torch.cat([cls_token, mut_token], dim=-1) # (B, embed_dim * 2)

        # 5. Output Heads
        preds = {}
        preds['pred_deform'] = self.head_deform(pooled).squeeze(-1)

        if self.model_config in ['V1', 'V3']:
            preds['pred_ca'] = F.relu(self.head_ca(pooled).squeeze(-1))
        else:
            preds['pred_ca'] = torch.zeros_like(preds['pred_deform'])

        if self.model_config in ['V2', 'V3']:
            logits_loss = self.head_loss(pooled).squeeze(-1)
            logits_gain = self.head_gain(pooled).squeeze(-1)
            preds['prob_loss'] = torch.sigmoid(logits_loss)
            preds['prob_gain'] = torch.sigmoid(logits_gain)
            preds['logits_loss'] = logits_loss
            preds['logits_gain'] = logits_gain
        else:
            preds['prob_loss'] = torch.zeros_like(preds['pred_deform'])
            preds['prob_gain'] = torch.zeros_like(preds['pred_deform'])

        if return_attention:
            preds['attention_weights'] = all_attns

        return preds

def build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3', dropout=0.1):
    if scale == 'G-A':
        return GeometryAwareViT(
            embed_dim=128,
            n_heads=4,
            n_blocks=4,
            mlp_ratio=2,
            dropout=dropout,
            geom_config=geom_config,
            model_config=model_config,
            scale='G-A'
        )
    elif scale == 'G-B':
        return GeometryAwareViT(
            embed_dim=160,
            n_heads=5,
            n_blocks=5,
            mlp_ratio=2,
            dropout=dropout,
            geom_config=geom_config,
            model_config=model_config,
            scale='G-B'
        )
    else:
        raise ValueError(f"Unknown scale: {scale}")

if __name__ == '__main__':
    print("=" * 80)
    print("STAGE 21: GEOMETRY-AWARE ViT ARCHITECTURE VALIDATION")
    print("=" * 80)

    configs = ['G0', 'G1', 'G2', 'G3', 'G4']
    for cfg in configs:
        m = build_geometry_vit_model(scale='G-A', geom_config=cfg, model_config='V3')
        p_count = m.count_parameters()
        print(f"Model ViT-Small-A ({cfg}-V3): {p_count:,} parameters")

    m_gb = build_geometry_vit_model(scale='G-B', geom_config='G4', model_config='V3')
    print(f"Model ViT-Scale-B (G4-V3):    {m_gb.count_parameters():,} parameters")

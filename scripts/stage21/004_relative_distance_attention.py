"""
004_relative_distance_attention.py
Stage 21 Script 004: Learned Relative Geometric Structural Attention Modules

Implements:
1. RelativeGeometricBias:
   Learned relative positional and 3D structural bias added directly to attention logits:
   A'_{ij} = (Q_i K_j^T) / sqrt(d_k) + B_{ij}
   where B_{ij} integrates:
   - Euclidean distance bins (5 bins) + Continuous RBF kernels (8 kernels)
   - Sequence separation bins (6 bins)
   - Pairwise structural role relations (4 bins)
2. Configurations:
   - G0: Zero bias (standard Stage 20 self-attention)
   - G1: Distance bias only (binned + continuous RBF)
   - G2: Distance + Sequence relation bias
   - G3: Distance + Structural role relation bias
   - G4: Full geometry-aware structural bias (distance + sequence + role)
3. GeometryAwareTransformerBlock:
   Pre-LN transformer block with geometric attention logits bias and attention extraction.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RadialBasisFunctions(nn.Module):
    """Continuous Gaussian RBF expansion over Euclidean distances."""
    def __init__(self, num_rbf=8, r_min=0.0, r_max=16.0):
        super().__init__()
        self.num_rbf = num_rbf
        centers = torch.linspace(r_min, r_max, num_rbf)
        self.register_buffer('centers', centers)
        gamma = 1.0 / (2.0 * ((r_max - r_min) / (num_rbf - 1)) ** 2)
        self.register_buffer('gamma', torch.tensor(gamma))

    def forward(self, d):
        # d: (B, L, L)
        # returns: (B, L, L, num_rbf)
        d_expand = d.unsqueeze(-1) # (B, L, L, 1)
        rbf = torch.exp(-self.gamma * (d_expand - self.centers) ** 2)
        return rbf

class LearnedGeometricBias(nn.Module):
    """
    Computes per-head attention logit bias matrix B in R^(B, H, L, L)
    based on relative 3D geometry and sequence relationships.
    """
    def __init__(self, n_heads=4, geom_config='G4', num_rbf=8):
        super().__init__()
        self.n_heads = n_heads
        self.geom_config = geom_config

        if geom_config in ['G1', 'G2', 'G3', 'G4']:
            # Distance bin embedding: 5 bins -> n_heads
            self.dist_bin_emb = nn.Embedding(5, n_heads)
            # Continuous RBF projection: num_rbf -> n_heads
            self.rbf = RadialBasisFunctions(num_rbf=num_rbf, r_min=0.0, r_max=16.0)
            self.rbf_proj = nn.Linear(num_rbf, n_heads, bias=False)

        if geom_config in ['G2', 'G4']:
            # Sequence separation embedding: 6 bins -> n_heads
            self.seq_bin_emb = nn.Embedding(6, n_heads)

        if geom_config in ['G3', 'G4']:
            # Structural role relationship embedding: 4 categories -> n_heads
            self.role_emb = nn.Embedding(4, n_heads)

    def forward(self, dist_matrix, dist_bins, seq_bins, pair_roles):
        # dist_matrix: (B, L, L)
        # dist_bins, seq_bins, pair_roles: (B, L, L) int64
        # Returns: (B, H, L, L) bias matrix
        if self.geom_config == 'G0':
            return None

        B, L, _ = dist_matrix.shape
        bias = torch.zeros(B, L, L, self.n_heads, device=dist_matrix.device, dtype=dist_matrix.dtype)

        if self.geom_config in ['G1', 'G2', 'G3', 'G4']:
            # Binned distance bias
            b_dist_bin = self.dist_bin_emb(dist_bins) # (B, L, L, H)
            # Continuous RBF bias
            rbf_feats = self.rbf(dist_matrix) # (B, L, L, num_rbf)
            b_rbf = self.rbf_proj(rbf_feats) # (B, L, L, H)
            bias = bias + b_dist_bin + b_rbf

        if self.geom_config in ['G2', 'G4']:
            b_seq = self.seq_bin_emb(seq_bins) # (B, L, L, H)
            bias = bias + b_seq

        if self.geom_config in ['G3', 'G4']:
            b_role = self.role_emb(pair_roles) # (B, L, L, H)
            bias = bias + b_role

        # Permute to (B, H, L, L) to align with multihead attention logits
        bias = bias.permute(0, 3, 1, 2)
        return bias

class RelativeGeometricAttention(nn.Module):
    """
    Multi-Head Self-Attention with learned relative geometric structural bias.
    Computes: softmax( (Q K^T) / sqrt(d_k) + B_geom + mask ) V
    """
    def __init__(self, embed_dim=128, n_heads=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        assert self.head_dim * n_heads == embed_dim, "embed_dim must be divisible by n_heads"
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, geom_bias=None, key_padding_mask=None):
        # x: (B, L, D)
        # geom_bias: (B, H, L, L) or None
        # key_padding_mask: (B, L) bool (True for padding tokens to ignore)
        B, L, D = x.shape

        q = self.q_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2) # (B, H, L, d_k)
        k = self.k_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2) # (B, H, L, d_k)
        v = self.v_proj(x).view(B, L, self.n_heads, self.head_dim).transpose(1, 2) # (B, H, L, d_k)

        # Dot-product attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale # (B, H, L, L)

        # Add learned relative geometric bias if present
        if geom_bias is not None:
            scores = scores + geom_bias

        # Apply padding mask
        if key_padding_mask is not None:
            # key_padding_mask is (B, L), True means ignore
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2) # (B, 1, 1, L)
            scores = scores.masked_fill(mask, float('-inf'))

        # Softmax and attention weights
        attn_weights = F.softmax(scores, dim=-1)
        # Handle all-masked rows if any
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights_dropped = self.dropout(attn_weights)

        context = torch.matmul(attn_weights_dropped, v) # (B, H, L, d_k)
        context = context.transpose(1, 2).contiguous().view(B, L, D) # (B, L, D)
        out = self.out_proj(context)

        return out, attn_weights

class GeometryTransformerBlock(nn.Module):
    """Transformer block with Geometric Relative Attention and FeedForward MLP."""
    def __init__(self, embed_dim=128, n_heads=4, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = RelativeGeometricAttention(embed_dim, n_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, geom_bias=None, key_padding_mask=None):
        # Pre-LN attention
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.attn(norm_x, geom_bias=geom_bias, key_padding_mask=key_padding_mask)
        x = x + attn_out
        # Pre-LN MLP
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights

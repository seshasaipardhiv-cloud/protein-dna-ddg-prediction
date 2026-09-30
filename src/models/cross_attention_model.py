"""
Model I: Cross-Attention Multimodal Neural Network for Mutation ΔΔG Prediction.
Fuses pretrained ESM-2 sequence embeddings (1280-dim) with 3D EGNN invariant graph embeddings (128-dim)
and physical/biophysical features using bidirectional multi-head cross-attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttentionMultimodalModel(nn.Module):
    def __init__(self, esm_dim=1280, graph_dim=128, extra_dim=35, hidden_dim=128, num_heads=4, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Projections to common latent attention dimension
        self.seq_proj = nn.Sequential(
            nn.Linear(esm_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.graph_proj = nn.Sequential(
            nn.Linear(graph_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.extra_proj = nn.Sequential(
            nn.Linear(extra_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU()
        )

        # Cross-Attention: Sequence attends to Graph structure
        self.cross_attn_seq_to_graph = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        # Cross-Attention: Graph attends to Sequence
        self.cross_attn_graph_to_seq = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.norm_seq = nn.LayerNorm(hidden_dim)
        self.norm_graph = nn.LayerNorm(hidden_dim)

        # Fusion MLP
        # Concat: seq_proj (hidden_dim) + attn_seq (hidden_dim) + graph_proj (hidden_dim) + attn_graph (hidden_dim) + extra (hidden_dim // 2)
        total_fusion_dim = hidden_dim * 4 + hidden_dim // 2

        self.fusion_head = nn.Sequential(
            nn.Linear(total_fusion_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_seq, x_graph, x_extra):
        # x_seq: [B, esm_dim]
        # x_graph: [B, graph_dim]
        # x_extra: [B, extra_dim]

        h_seq = self.seq_proj(x_seq)      # [B, hidden_dim]
        h_graph = self.graph_proj(x_graph) # [B, hidden_dim]
        h_extra = self.extra_proj(x_extra) # [B, hidden_dim // 2]

        # Reshape for multi-head attention: [B, 1, hidden_dim]
        seq_tokens = h_seq.unsqueeze(1)
        graph_tokens = h_graph.unsqueeze(1)

        # Cross-attention
        attn_seq, _ = self.cross_attn_seq_to_graph(query=seq_tokens, key=graph_tokens, value=graph_tokens)
        attn_graph, _ = self.cross_attn_graph_to_seq(query=graph_tokens, key=seq_tokens, value=seq_tokens)

        # Residual + Norm
        out_seq = self.norm_seq(seq_tokens + attn_seq).squeeze(1)       # [B, hidden_dim]
        out_graph = self.norm_graph(graph_tokens + attn_graph).squeeze(1) # [B, hidden_dim]

        # Concatenate multimodal features
        fused = torch.cat([h_seq, out_seq, h_graph, out_graph, h_extra], dim=-1)

        # Predict DeltaDeltaG
        pred_ddg = self.fusion_head(fused)
        return pred_ddg.squeeze(-1)

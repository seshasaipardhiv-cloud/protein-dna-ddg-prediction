"""
004_vit_models.py
Stage 20 Script 004: Structure-Aware Vision Transformer Architecture (PyTorch)

Implements:
1. Positional Encodings:
   - P0: Standard learned 1D positional encoding
   - P1: Sequence position + radial distance encoding
   - P2: Sequence position + radial distance + interface-role embedding
2. Input Embedding:
   - Token physical features (16-dim) linear projection
   - Token subtype embedding (amino acids & nucleotides)
   - Combined with positional encoding and Pre-LayerNorm
3. Transformer Blocks:
   - MultiheadSelfAttention with full attention weights recording
   - Feedforward MLP (GELU, ratio=2)
   - Pre-LN residual connections and dropout
4. Model Configurations:
   - V0: Deformation only (Head 1)
   - V1: Deformation + C-alpha displacement (Head 1 + Head 2)
   - V2: Deformation + Contact loss/gain (Head 1 + Head 3 + Head 4)
   - V3: All validated structural heads (Heads 1, 2, 3, 4)
5. Parameter Scales:
   - ViT-Small-A: embed_dim=128, n_heads=4, n_blocks=4, dropout=0.1
   - ViT-Small-B: embed_dim=192, n_heads=6, n_blocks=6, dropout=0.1
   - ViT-Small-C: embed_dim=256, n_heads=8, n_blocks=6, dropout=0.1

Outputs:
- reports/stage20_vit_architecture.md
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

class StructureTransformerBlock(nn.Module):
    """Transformer encoder block with full attention weight extraction for mechanistic interpretability."""
    def __init__(self, embed_dim, n_heads, mlp_ratio=2, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, key_padding_mask=None):
        # Pre-LN attention
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.attn(
            norm_x, norm_x, norm_x,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False # Return (batch, heads, seq, seq)
        )
        x = x + attn_out
        # Pre-LN MLP
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights

class StructureViT(nn.Module):
    """
    Structure-Aware Vision Transformer for Protein-DNA Interface Perturbations.
    Operates on a sequence of mutation-centered structural tokens strictly derived from WT coordinates.
    """
    def __init__(
        self,
        embed_dim=128,
        n_heads=4,
        n_blocks=4,
        mlp_ratio=2,
        dropout=0.1,
        pos_type='P2',
        model_config='V3',
        max_len=128,
        feat_dim=16
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.n_blocks = n_blocks
        self.pos_type = pos_type
        self.model_config = model_config
        self.max_len = max_len

        # 1. Input Projections
        self.feat_proj = nn.Linear(feat_dim, embed_dim)
        self.subtype_emb = nn.Embedding(24, embed_dim) # 20 amino acids + 4 nucleotides
        self.pos_emb = nn.Embedding(max_len, embed_dim)

        if pos_type in ['P1', 'P2']:
            self.dist_mlp = nn.Sequential(
                nn.Linear(1, embed_dim // 2),
                nn.GELU(),
                nn.Linear(embed_dim // 2, embed_dim)
            )

        if pos_type == 'P2':
            # Roles: 0:[CLS], 1:[MUT], 2:Prot_Core, 3:Prot_Iface, 4:DNA_Core, 5:DNA_Iface
            self.role_emb = nn.Embedding(6, embed_dim)

        self.in_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

        # 2. Transformer Encoder Blocks
        self.blocks = nn.ModuleList([
            StructureTransformerBlock(embed_dim, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.out_norm = nn.LayerNorm(embed_dim)

        # 3. Readout Heads (Built on pooled [CLS] token at index 0)
        # Head 1: 8A Internal Deformation (regression)
        self.head_deform = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1)
        )

        # Head 2: Kabsch C-alpha displacement (regression)
        if model_config in ['V1', 'V3']:
            self.head_ca = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 1)
            )
        else:
            self.head_ca = None

        # Head 3 & 4: Contact Loss and Contact Gain Probabilities (binary classification logits)
        if model_config in ['V2', 'V3']:
            self.head_loss = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 1)
            )
            self.head_gain = nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, 1)
            )
        else:
            self.head_loss = None
            self.head_gain = None

    def forward(self, features, subtypes, roles, distances, key_padding_mask=None, return_attention=False):
        """
        features: (B, L, 16)
        subtypes: (B, L)
        roles: (B, L)
        distances: (B, L)
        key_padding_mask: (B, L) - True for padded positions
        """
        B, L, _ = features.shape
        seq_idx = torch.arange(L, device=features.device).unsqueeze(0).expand(B, L)

        # Compute token embeddings
        x = self.feat_proj(features) + self.subtype_emb(subtypes)

        # Positional Encoding
        pe = self.pos_emb(seq_idx)
        if self.pos_type in ['P1', 'P2']:
            dist_feat = distances.unsqueeze(-1) # (B, L, 1)
            pe = pe + self.dist_mlp(dist_feat)
        if self.pos_type == 'P2':
            pe = pe + self.role_emb(roles)

        x = x + pe
        x = self.in_norm(x)
        x = self.dropout(x)

        # Transformer blocks
        all_attentions = []
        for blk in self.blocks:
            x, attn_w = blk(x, key_padding_mask=key_padding_mask)
            if return_attention:
                all_attentions.append(attn_w)

        x = self.out_norm(x)

        # Readout from [CLS] token (index 0)
        cls_rep = x[:, 0, :]

        preds = {}
        # Head 1: Deformation
        preds['pred_deform'] = self.head_deform(cls_rep).squeeze(-1)

        # Head 2: C-alpha displacement
        if self.head_ca is not None:
            preds['pred_ca'] = self.head_ca(cls_rep).squeeze(-1)

        # Head 3 & 4: Contact Loss and Contact Gain
        if self.head_loss is not None:
            preds['logits_loss'] = self.head_loss(cls_rep).squeeze(-1)
            preds['prob_loss'] = torch.sigmoid(preds['logits_loss'])
        if self.head_gain is not None:
            preds['logits_gain'] = self.head_gain(cls_rep).squeeze(-1)
            preds['prob_gain'] = torch.sigmoid(preds['logits_gain'])

        if return_attention:
            preds['attention_weights'] = all_attentions # List of (B, heads, L, L)

        return preds

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def build_vit_model(scale='Small-A', pos_type='P2', model_config='V3', max_len=128):
    configs = {
        'Small-A': {'embed_dim': 128, 'n_heads': 4, 'n_blocks': 4, 'mlp_ratio': 2, 'dropout': 0.1},
        'Small-B': {'embed_dim': 192, 'n_heads': 6, 'n_blocks': 6, 'mlp_ratio': 2, 'dropout': 0.1},
        'Small-C': {'embed_dim': 256, 'n_heads': 8, 'n_blocks': 6, 'mlp_ratio': 2, 'dropout': 0.1}
    }
    cfg = configs[scale]
    return StructureViT(
        embed_dim=cfg['embed_dim'],
        n_heads=cfg['n_heads'],
        n_blocks=cfg['n_blocks'],
        mlp_ratio=cfg['mlp_ratio'],
        dropout=cfg['dropout'],
        pos_type=pos_type,
        model_config=model_config,
        max_len=max_len
    )

def main():
    print("=" * 80)
    print("STAGE 20 - SCRIPT 004: STRUCTURE-AWARE ViT ARCHITECTURE AUDIT")
    print("=" * 80)

    scales = ['Small-A', 'Small-B', 'Small-C']
    configs = ['V0', 'V1', 'V2', 'V3']
    pos_types = ['P0', 'P1', 'P2']

    rep_lines = [
        "# Stage 20: Structure-Aware Vision Transformer Architecture Specification\n\n",
        "## 1. Architectural Design & Parameter Budget\n\n",
        "Rather than destructively rasterizing 3D protein–DNA structures into naive 2D pixels, ",
        "the Stage 20 Vision Transformer operates directly on a **physically meaningful sequence of structural tokens** ",
        "centered around the mutation site in the wild-type complex.\n\n",
        "### Parameter Budget Audit (N=303 Development Observations)\n\n",
        "| Architecture | Embed Dim | Heads | Blocks | MLP Ratio | Dropout | Trainable Params | Observations | Params / Obs |\n",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n"
    ]

    for sc in scales:
        m = build_vit_model(scale=sc, pos_type='P2', model_config='V3')
        p_count = m.count_parameters()
        ratio = p_count / 303.0
        print(f"ViT-{sc}: {p_count:,} params ({ratio:.1f} params/observation)")
        rep_lines.append(f"| **ViT-{sc}** | {m.embed_dim} | {m.n_heads} | {m.n_blocks} | 2 | 0.1 | {p_count:,} | 303 | {ratio:.1f} |\n")

    rep_lines.extend([
        "\n> **Scientific Observation on Parameter Scaling:**\n",
        "> In structural bioinformatics with $N=303$ experimental observations, even `ViT-Small-A` possesses ~595k parameters ",
        "> (~1,962 params/sample). Consequently, heavy regularization (dropout=0.1, weight decay=1e-4, early stopping) ",
        "> is essential to prevent parameter over-allocation.\n\n",
        "## 2. Multi-Task Readout Head Configurations\n\n",
        "| Configuration | Head 1: 8A Deform | Head 2: Ca Displ | Head 3: Contact Loss | Head 4: Contact Gain | Scientific Focus |\n",
        "| :--- | :---: | :---: | :---: | :---: | :--- |\n",
        "| **V0** | Yes (MSE) | No | No | No | Primary continuous geometric deformation alone |\n",
        "| **V1** | Yes (MSE) | Yes (MSE) | No | No | Multi-target continuous geometric displacement |\n",
        "| **V2** | Yes (MSE) | No | Yes (BCE) | Yes (BCE) | Hybrid continuous deformation + discrete contact remodeling |\n",
        "| **V3** | Yes (MSE) | Yes (MSE) | Yes (BCE) | Yes (BCE) | Full multitask structural representation |\n\n",
        "## 3. Structure-Aware Positional Encodings\n\n",
        "1. **P0 (Learned 1D Position):** Standard learned sequence positional embedding $E_{\\text{pos}}(i)$.\n",
        "2. **P1 (Position + 3D Radial Distance):** $E_{\\text{pos}}(i) + \\text{MLP}_{\\text{dist}}(r_i)$, where $r_i$ is the exact 3D Euclidean distance from token $i$ to mutation $\\text{C}\\alpha$.\n",
        "3. **P2 (Position + Radial Distance + Interface Role):** $E_{\\text{pos}}(i) + \\text{MLP}_{\\text{dist}}(r_i) + E_{\\text{role}}(\\text{role}_i)$, explicitly encoding biological functional identity (`[CLS]`, `[MUT]`, `Prot_Core`, `Prot_Interface`, `DNA_Core`, `DNA_Interface`).\n"
    ])

    rep_md = Path("reports/stage20_vit_architecture.md")
    with open(rep_md, "w", encoding="utf-8") as f:
        f.writelines(rep_lines)
    print(f"\n[SAVED] Architecture report written to {rep_md}")

if __name__ == '__main__':
    main()

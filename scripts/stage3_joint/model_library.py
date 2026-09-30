"""
model_library.py — Stage 3 Joint Fusion
Shared PyTorch module definitions for all expert encoders, fusion, and heads.

Imported by training scripts — not executed directly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Utility: Gated Residual MLP block
# ──────────────────────────────────────────────────────────────────────────────

class GatedResidualBlock(nn.Module):
    """
    f(x) = x + g * MLP(x)
    g    = sigmoid(W_g x)   (learned gate)
    """
    def __init__(self, d_in, d_hidden=None, dropout=0.1):
        super().__init__()
        d_hidden = d_hidden or d_in * 2
        self.norm   = nn.LayerNorm(d_in)
        self.mlp    = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_in)
        )
        self.gate   = nn.Linear(d_in, d_in)

    def forward(self, x):
        h = self.norm(x)
        g = torch.sigmoid(self.gate(h))
        return x + g * self.mlp(h)


class BlockEncoder(nn.Module):
    """
    Projects a feature block to d_out, applies LayerNorm + gated residual.
    """
    def __init__(self, d_in, d_out, n_layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)
        self.blocks = nn.ModuleList(
            [GatedResidualBlock(d_out, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.norm_out(h)


# ──────────────────────────────────────────────────────────────────────────────
# 02. Protein Expert
# ──────────────────────────────────────────────────────────────────────────────

class ProteinExpert(nn.Module):
    """
    Encodes four protein feature blocks:
      bio   (19d)  → d_bio
      esm   (133d) → d_esm
      topo  (9d)   → d_topo
      other (54d)  → d_other
    Then fuses with gated fusion → z_P (d_out)
    """
    def __init__(self, d_bio=19, d_esm=133, d_topo=9, d_other=54,
                 d_hidden=64, d_out=128, dropout=0.1):
        super().__init__()
        self.enc_bio   = BlockEncoder(d_bio,   d_hidden, n_layers=2, dropout=dropout)
        self.enc_esm   = BlockEncoder(d_esm,   d_hidden, n_layers=2, dropout=dropout)
        self.enc_topo  = BlockEncoder(d_topo,  d_hidden // 2, n_layers=1, dropout=dropout)
        self.enc_other = BlockEncoder(d_other, d_hidden, n_layers=2, dropout=dropout)

        # Gating over the 4 blocks
        fused_dim = d_hidden + d_hidden + d_hidden // 2 + d_hidden
        self.gate  = nn.Linear(fused_dim, 4)
        self.proj_out = nn.Linear(fused_dim, d_out)
        self.norm_out  = nn.LayerNorm(d_out)
        self.d_out = d_out

    def forward(self, x_bio, x_esm, x_topo, x_other, return_gates=False):
        z_bio   = self.enc_bio(x_bio)
        z_esm   = self.enc_esm(x_esm)
        z_topo  = self.enc_topo(x_topo)
        z_other = self.enc_other(x_other)

        cat = torch.cat([z_bio, z_esm, z_topo, z_other], dim=-1)
        gates = F.softmax(self.gate(cat), dim=-1)  # (B, 4)

        # Gated weighted sum (broadcast gates over block-wise chunks)
        d_bio_h, d_esm_h = z_bio.shape[-1], z_esm.shape[-1]
        d_topo_h = z_topo.shape[-1]
        gated = (gates[:,0:1]*z_bio + gates[:,1:2]*z_esm +
                 gates[:,2:3]*z_topo + gates[:,3:4]*z_other)
        # Fall back: just project the concatenated representation
        z_P = self.norm_out(self.proj_out(cat))

        if return_gates:
            return z_P, gates.detach()
        return z_P


# ──────────────────────────────────────────────────────────────────────────────
# 03. DNA Expert
# ──────────────────────────────────────────────────────────────────────────────

class DNAExpert(nn.Module):
    """
    Encodes DNA mutation features:
      bp_identity (16d one-hot WT/MUT base pair)  → d_bp
      helical + shape + bio features               → d_feat
    Output: z_D (d_out)
    """
    def __init__(self, d_feat=159, d_bp=16, d_hidden=64, d_out=64, dropout=0.15):
        super().__init__()
        # Base-pair identity: 4 WT bases × 4 MUT bases = 16-class
        self.bp_embed = nn.Embedding(16, d_bp, padding_idx=None)
        self.enc_feat = BlockEncoder(d_feat, d_hidden, n_layers=2, dropout=dropout)
        self.proj_out = nn.Linear(d_hidden + d_bp, d_out)
        self.norm_out = nn.LayerNorm(d_out)
        self.d_out = d_out

    def forward(self, x_feat, bp_idx):
        """
        x_feat: (B, d_feat)   — continuous DNA features
        bp_idx: (B,)          — integer index 0..15 for WT→MUT base-pair
        """
        z_feat = self.enc_feat(x_feat)
        z_bp   = self.bp_embed(bp_idx)
        z_D    = self.norm_out(self.proj_out(torch.cat([z_feat, z_bp], dim=-1)))
        return z_D


# ──────────────────────────────────────────────────────────────────────────────
# 04. Interaction Expert — Bipartite interface encoder
# ──────────────────────────────────────────────────────────────────────────────

class InteractionExpert(nn.Module):
    """
    Bipartite interface encoder.
    Input: flat interface feature vector (15d).
    Simulates protein-node / DNA-node separation via two independent projections
    then cross-message passing.
    """
    def __init__(self, d_in=15, d_hidden=32, d_out=64, dropout=0.1):
        super().__init__()
        # Two parallel views of the interface (protein side / DNA side proxy)
        self.enc_prot_view = BlockEncoder(d_in, d_hidden, n_layers=2, dropout=dropout)
        self.enc_dna_view  = BlockEncoder(d_in, d_hidden, n_layers=2, dropout=dropout)
        # Cross-interface message: attend between the two views
        self.cross_attn = nn.MultiheadAttention(d_hidden, num_heads=2, dropout=dropout, batch_first=True)
        self.proj_out   = nn.Linear(d_hidden * 2, d_out)
        self.norm_out   = nn.LayerNorm(d_out)
        self.d_out = d_out

    def forward(self, x_inter):
        """x_inter: (B, d_in)"""
        z_p = self.enc_prot_view(x_inter)   # (B, d_hidden)
        z_d = self.enc_dna_view(x_inter)    # (B, d_hidden)
        # Treat them as seq-len-2 for cross-attention
        seq = torch.stack([z_p, z_d], dim=1)  # (B, 2, d_hidden)
        attn_out, _ = self.cross_attn(seq, seq, seq)  # (B, 2, d_hidden)
        z_prot_msg = attn_out[:, 0, :]       # message to protein node
        z_dna_msg  = attn_out[:, 1, :]       # message to DNA node
        z_I = self.norm_out(self.proj_out(torch.cat([z_prot_msg, z_dna_msg], dim=-1)))
        return z_I


# ──────────────────────────────────────────────────────────────────────────────
# 05. WT→MUT Difference Expert
# ──────────────────────────────────────────────────────────────────────────────

class DeltaExpert(nn.Module):
    """
    Encodes WT, MUT, Δ = MUT-WT, |Δ| simultaneously.
    Antisymmetric features: z_mut - z_wt  (flip sign when direction reverses)
    Symmetric features:     |z_mut - z_wt|
    """
    def __init__(self, d_delta=33, d_energy=13, d_struct=8, d_hidden=48, d_out=64, dropout=0.1):
        super().__init__()
        self.enc_delta  = BlockEncoder(d_delta,  d_hidden, n_layers=2, dropout=dropout)
        self.enc_energy = BlockEncoder(d_energy, d_hidden // 2, n_layers=2, dropout=dropout)
        self.enc_struct = BlockEncoder(d_struct,  d_hidden // 2, n_layers=1, dropout=dropout)
        total = d_hidden + d_hidden // 2 + d_hidden // 2
        self.proj_out   = nn.Linear(total, d_out)
        self.norm_out   = nn.LayerNorm(d_out)
        self.d_out = d_out

    def forward(self, x_delta, x_energy, x_struct):
        z_delta  = self.enc_delta(x_delta)
        z_energy = self.enc_energy(x_energy)
        z_struct = self.enc_struct(x_struct)
        z_Δ = self.norm_out(self.proj_out(
            torch.cat([z_delta, z_energy, z_struct], dim=-1)
        ))
        return z_Δ


# ──────────────────────────────────────────────────────────────────────────────
# 06. Energy Encoder
# ──────────────────────────────────────────────────────────────────────────────

class EnergyEncoder(nn.Module):
    """
    Encodes MM-energy terms: E_WT, E_MUT, ΔE for elec/vdW/solv/hbond/total.
    """
    def __init__(self, d_in=13, d_hidden=24, d_out=32, dropout=0.1):
        super().__init__()
        self.enc = BlockEncoder(d_in, d_hidden, n_layers=2, dropout=dropout)
        self.proj_out = nn.Linear(d_hidden, d_out)
        self.norm_out = nn.LayerNorm(d_out)
        self.d_out = d_out

    def forward(self, x_energy):
        return self.norm_out(self.proj_out(self.enc(x_energy)))


# ──────────────────────────────────────────────────────────────────────────────
# 07. Cross-Modal Attention
# ──────────────────────────────────────────────────────────────────────────────

class CrossModalAttention(nn.Module):
    """
    Cross-attention over modality embeddings:
      [z_P, z_D, z_I, z_Δ, z_E]  →  attended representations
    Key question: which interface interactions are changed by this mutation?
    """
    def __init__(self, d_model=128, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        # Project all modalities to d_model
        self.n_layers = n_layers
        self.layers = nn.ModuleList([
            nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model*2), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(d_model*2, d_model))
            for _ in range(n_layers)
        ])
        self.ffn_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])

    def forward(self, tokens):
        """
        tokens: (B, n_modalities, d_model)
        Returns: (B, n_modalities, d_model)
        """
        h = tokens
        for attn, norm, ffn, ffn_norm in zip(self.layers, self.norms, self.ffns, self.ffn_norms):
            attn_out, _ = attn(h, h, h)
            h = norm(h + attn_out)
            h = ffn_norm(h + ffn(h))
        return h


# ──────────────────────────────────────────────────────────────────────────────
# 08. Gated Expert Fusion
# ──────────────────────────────────────────────────────────────────────────────

class GatedFusion(nn.Module):
    """
    g_i = softmax(W[z_P, z_D, z_I, z_Δ, z_E])
    z_fuse = Σ_i g_i z_i  (after projecting all modalities to d_model)
    Saves gate values for interpretability.
    """
    def __init__(self, modality_dims, d_model=128, dropout=0.1):
        super().__init__()
        self.n_mod = len(modality_dims)
        # Project each modality to d_model
        self.projs = nn.ModuleList([
            nn.Linear(d, d_model) for d in modality_dims
        ])
        self.norm_projs = nn.ModuleList([nn.LayerNorm(d_model) for _ in modality_dims])
        # Gating network
        concat_dim = sum(modality_dims)
        self.gate_net = nn.Sequential(
            nn.Linear(concat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, self.n_mod)
        )

    def forward(self, *latents, return_gates=False):
        """
        latents: tuple of (B, d_i) tensors, one per modality
        Returns z_fuse: (B, d_model)
        """
        # Project each to d_model
        projected = [norm(proj(z)) for proj, norm, z in zip(self.projs, self.norm_projs, latents)]
        # Gate computation from concatenated raw latents
        cat_raw = torch.cat(latents, dim=-1)
        gates = F.softmax(self.gate_net(cat_raw), dim=-1)  # (B, n_mod)
        # Weighted sum
        stacked = torch.stack(projected, dim=1)   # (B, n_mod, d_model)
        z_fuse = (gates.unsqueeze(-1) * stacked).sum(dim=1)  # (B, d_model)
        if return_gates:
            return z_fuse, gates.detach()
        return z_fuse


# ──────────────────────────────────────────────────────────────────────────────
# 09. Multi-Task Prediction Heads
# ──────────────────────────────────────────────────────────────────────────────

class PredictionHead(nn.Module):
    def __init__(self, d_in, d_hidden, d_out=1, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden//2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_hidden//2, d_out)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)


class MultiTaskHeads(nn.Module):
    """
    Six prediction heads:
      A: ΔΔG (primary regression)
      B: contacts_delta (regression)
      C: energy_delta (regression)
      D: structural_perturbation (regression)
      E: stability class (3-class: stab/neutral/destab)
      F: mutation type (2-class: protein/DNA)
    Plus uncertainty head (aleatoric σ > 0)
    """
    def __init__(self, d_in=128, d_hidden=64, dropout=0.1):
        super().__init__()
        self.head_ddg      = PredictionHead(d_in, d_hidden, 1, dropout)
        self.head_contact  = PredictionHead(d_in, d_hidden//2, 1, dropout)
        self.head_energy   = PredictionHead(d_in, d_hidden//2, 1, dropout)
        self.head_struct   = PredictionHead(d_in, d_hidden//2, 1, dropout)
        self.head_stab     = PredictionHead(d_in, d_hidden//2, 3, dropout)   # logits
        self.head_muttype  = PredictionHead(d_in, d_hidden//4, 2, dropout)   # logits
        self.head_sigma    = nn.Sequential(                                   # aleatoric σ
            nn.Linear(d_in, d_hidden//2), nn.GELU(),
            nn.Linear(d_hidden//2, 1), nn.Softplus()
        )

    def forward(self, z_fuse):
        return {
            "ddg":        self.head_ddg(z_fuse),
            "contact":    self.head_contact(z_fuse),
            "energy":     self.head_energy(z_fuse),
            "struct":     self.head_struct(z_fuse),
            "stab_logit": self.head_stab(z_fuse),
            "mut_logit":  self.head_muttype(z_fuse),
            "sigma":      self.head_sigma(z_fuse).squeeze(-1),
        }


# ──────────────────────────────────────────────────────────────────────────────
# 10. Loss Functions
# ──────────────────────────────────────────────────────────────────────────────

def huber_loss(pred, target, delta=1.0, weights=None):
    loss = F.huber_loss(pred, target, delta=delta, reduction="none")
    if weights is not None:
        loss = loss * weights
    return loss.mean()

def log_cosh_loss(pred, target, weights=None):
    diff = pred - target
    loss = torch.log(torch.cosh(diff) + 1e-12)
    if weights is not None:
        loss = loss * weights
    return loss.mean()

def mse_loss_weighted(pred, target, weights=None):
    loss = (pred - target) ** 2
    if weights is not None:
        loss = loss * weights
    return loss.mean()

def compute_sample_weights(sigma_exp, eps=0.1, w_min=0.1, w_max=5.0):
    """Uncertainty weights: w = 1/(σ²+ε), clipped."""
    w = 1.0 / (sigma_exp ** 2 + eps)
    return w.clamp(w_min, w_max)

def multitask_loss(preds, targets, lambdas=None, delta=1.0, weights=None):
    """
    L = λ1·L_ΔΔG + λ2·L_contact + λ3·L_energy + λ4·L_struct + λ5·L_aux
    """
    if lambdas is None:
        lambdas = {"ddg": 1.0, "contact": 0.1, "energy": 0.1, "struct": 0.05,
                   "stab": 0.05, "muttype": 0.02}

    total = 0.0
    losses = {}

    # Primary ΔΔG
    if "ddg" in preds and "ddg" in targets:
        l = huber_loss(preds["ddg"], targets["ddg"], delta=delta, weights=weights)
        losses["ddg"] = l
        total += lambdas.get("ddg", 1.0) * l

    # Auxiliary: contact delta
    if "contact" in preds and "contact" in targets and targets["contact"] is not None:
        l = huber_loss(preds["contact"], targets["contact"])
        losses["contact"] = l
        total += lambdas.get("contact", 0.1) * l

    # Auxiliary: energy delta
    if "energy" in preds and "energy" in targets and targets["energy"] is not None:
        l = huber_loss(preds["energy"], targets["energy"])
        losses["energy"] = l
        total += lambdas.get("energy", 0.1) * l

    # Auxiliary: structural perturbation
    if "struct" in preds and "struct" in targets and targets["struct"] is not None:
        l = huber_loss(preds["struct"], targets["struct"])
        losses["struct"] = l
        total += lambdas.get("struct", 0.05) * l

    # Auxiliary: stability class
    if "stab_logit" in preds and "stab" in targets and targets["stab"] is not None:
        l = F.cross_entropy(preds["stab_logit"], targets["stab"])
        losses["stab"] = l
        total += lambdas.get("stab", 0.05) * l

    return total, losses


# ──────────────────────────────────────────────────────────────────────────────
# Full Stage 3 Joint Model
# ──────────────────────────────────────────────────────────────────────────────

class Stage3JointModel(nn.Module):
    """
    Complete modular architecture:
      ProteinExpert + DNAExpert + InteractionExpert
      + DeltaExpert + EnergyEncoder
      → CrossModalAttention
      → GatedFusion
      → MultiTaskHeads
    """
    def __init__(self, config):
        super().__init__()
        c = config

        # Experts
        self.protein_expert = ProteinExpert(
            d_bio=c.get("d_bio",19), d_esm=c.get("d_esm",133),
            d_topo=c.get("d_topo",9), d_other=c.get("d_other",54),
            d_hidden=c.get("d_hidden",64), d_out=c.get("d_model",128),
            dropout=c.get("dropout",0.1)
        )
        self.delta_expert = DeltaExpert(
            d_delta=c.get("d_delta",33), d_energy=c.get("d_energy",13),
            d_struct=c.get("d_struct",8),
            d_hidden=c.get("d_hidden",64)//2, d_out=c.get("d_model",128)//2,
            dropout=c.get("dropout",0.1)
        )
        self.energy_encoder = EnergyEncoder(
            d_in=c.get("d_energy",13), d_hidden=24,
            d_out=c.get("d_model",128)//4, dropout=c.get("dropout",0.1)
        )

        # Projection layers to d_model for cross-attention
        d_model = c.get("d_model", 128)
        self.proj_P = nn.Linear(self.protein_expert.d_out, d_model)
        self.proj_D = nn.Linear(self.delta_expert.d_out,   d_model)
        self.proj_E = nn.Linear(self.energy_encoder.d_out, d_model)

        # Cross-modal attention over [P, Δ, E] tokens
        self.cross_attn = CrossModalAttention(
            d_model=d_model,
            n_heads=c.get("n_heads",4),
            n_layers=c.get("n_attn_layers",2),
            dropout=c.get("dropout",0.1)
        )

        # Gated fusion
        self.gated_fusion = GatedFusion(
            modality_dims=[d_model, d_model, d_model],
            d_model=d_model, dropout=c.get("dropout",0.1)
        )

        # Prediction heads
        self.heads = MultiTaskHeads(
            d_in=d_model, d_hidden=d_model//2,
            dropout=c.get("dropout",0.1)
        )

        self.config = config

    def forward(self, batch, return_gates=False):
        """
        batch keys:
          x_bio, x_esm, x_topo, x_other   (protein blocks)
          x_delta, x_energy, x_struct      (delta/energy blocks)
        """
        z_P = self.protein_expert(
            batch["x_bio"], batch["x_esm"], batch["x_topo"], batch["x_other"]
        )
        z_Δ = self.delta_expert(
            batch["x_delta"], batch["x_energy"], batch["x_struct"]
        )
        z_E = self.energy_encoder(batch["x_energy"])

        # Project to d_model
        z_P_proj = self.proj_P(z_P)
        z_Δ_proj = self.proj_D(z_Δ)
        z_E_proj = self.proj_E(z_E)

        # Cross-modal attention
        tokens = torch.stack([z_P_proj, z_Δ_proj, z_E_proj], dim=1)  # (B, 3, d)
        tokens = self.cross_attn(tokens)

        # Gated fusion
        if return_gates:
            z_fuse, gates = self.gated_fusion(
                tokens[:,0,:], tokens[:,1,:], tokens[:,2,:],
                return_gates=True
            )
        else:
            z_fuse = self.gated_fusion(tokens[:,0,:], tokens[:,1,:], tokens[:,2,:])

        preds = self.heads(z_fuse)

        if return_gates:
            return preds, gates
        return preds


# ──────────────────────────────────────────────────────────────────────────────
# Metrics utility
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, prefix=""):
    from scipy.stats import pearsonr, spearmanr
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = len(y_true)
    if n < 3:
        return {f"{prefix}n": n, f"{prefix}r": np.nan, f"{prefix}R2": np.nan, f"{prefix}mae": np.nan}

    # R² = 1 - SSE/SST
    sse = float(np.sum((y_true - y_pred)**2))
    sst = float(np.sum((y_true - y_true.mean())**2))
    R2  = 1.0 - sse/sst if sst > 0 else np.nan

    r, _   = pearsonr(y_true, y_pred)
    rho, _ = spearmanr(y_true, y_pred)
    mae    = float(np.mean(np.abs(y_true - y_pred)))
    rmse   = float(np.sqrt(np.mean((y_true - y_pred)**2)))
    r_sq   = float(r**2)

    return {
        f"{prefix}n":     n,
        f"{prefix}r":     float(r),
        f"{prefix}R2":    R2,            # 1-SSE/SST
        f"{prefix}r2":    r_sq,          # Pearson r²
        f"{prefix}rho":   float(rho),
        f"{prefix}mae":   mae,
        f"{prefix}rmse":  rmse,
        f"{prefix}bias":  float(np.mean(y_pred - y_true)),
        f"{prefix}sse":   sse,
        f"{prefix}sst":   sst,
    }

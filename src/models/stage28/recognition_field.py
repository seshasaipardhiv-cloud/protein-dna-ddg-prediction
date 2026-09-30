"""
Stage 28 — Recognition Energy Field
====================================
Central model: Protein Residue × DNA Position interaction matrix.

Architecture:
    R(i, j) = R_base(i, j) + R_shape(i, j) + R_context(i, j)

    where:
        R_base(i,j)    = P_i^T W_base Q_j     (direct base readout)
        R_shape(i,j)   = P_i^T W_shape S_j    (DNA shape readout)
        R_context(i,j) = P_i^T W_ctx C_j      (local context readout)

    E_rec(WT)  = sum_i sum_j A_ij * R_WT(i,j)
    E_rec(MUT) = sum_i sum_j A_ij * R_MUT(i,j)
    delta_E    = E_rec(WT) - E_rec(MUT)
    ddG_hat    = a * delta_E + b   (thermodynamic calibration)

SIGN CONVENTION:
    ΔΔG_project = ΔG_WT - ΔG_MUT
    A positive ΔΔG means the mutation destabilizes binding.
    All features and predictions follow this convention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Low-Rank Interaction Operator
# ─────────────────────────────────────────────────────────────────────────────

class LowRankInteraction(nn.Module):
    """
    Low-rank bilinear interaction:  P^T W Q   where W has rank r.
    W = U^T V, U in R^{r x prot_dim}, V in R^{r x dna_dim}.
    Output: scalar (summed) or vector (per-rank).
    """

    def __init__(self, prot_dim: int, dna_dim: int, rank: int = 16):
        super().__init__()
        self.rank = rank
        # W = U^T V where U: (rank, prot_dim), V: (rank, dna_dim)
        self.U = nn.Parameter(torch.randn(rank, prot_dim) * 0.01)
        self.V = nn.Parameter(torch.randn(rank, dna_dim) * 0.01)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        """
        P: (..., prot_dim)
        Q: (..., dna_dim)
        returns: (...,) scalar interaction energy
        """
        # P_proj: (..., rank)
        P_proj = torch.matmul(P, self.U.T)
        # Q_proj: (..., rank)
        Q_proj = torch.matmul(Q, self.V.T)
        # element-wise product then sum -> scalar
        interaction = (P_proj * Q_proj).sum(dim=-1)
        return interaction + self.bias


# ─────────────────────────────────────────────────────────────────────────────
# Contact Attention Weights A_ij
# ─────────────────────────────────────────────────────────────────────────────

class ContactAttention(nn.Module):
    """
    Computes soft contact attention weights A_ij from protein-DNA
    geometric descriptors (distance-based soft weighting).
    Input: geometric features (distance to interface, DNA contact metrics, etc.)
    """

    def __init__(self, geo_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(geo_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
            nn.Sigmoid()
        )

    def forward(self, geo: torch.Tensor) -> torch.Tensor:
        """geo: (N, geo_dim) -> (N,) soft weight in [0,1]"""
        return self.net(geo).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Recognition Energy Components
# ─────────────────────────────────────────────────────────────────────────────

class BaseReadoutField(nn.Module):
    """
    R_base(i,j) = direct base recognition between protein residue i and
    DNA position j, implemented as a low-rank bilinear product.
    """

    def __init__(self, prot_dim: int, dna_base_dim: int, rank: int = 16):
        super().__init__()
        self.interaction = LowRankInteraction(prot_dim, dna_base_dim, rank)
        self.norm = nn.LayerNorm(prot_dim)

    def forward(self, P: torch.Tensor, Q_base: torch.Tensor) -> torch.Tensor:
        """
        P: (N, prot_dim) — protein residue embedding (WT or MUT delta)
        Q_base: (N, dna_base_dim) — DNA base/sequence embedding
        returns: (N,) recognition energy
        """
        P_normed = self.norm(P)
        return self.interaction(P_normed, Q_base)


class ShapeReadoutField(nn.Module):
    """
    R_shape(i,j) = DNA shape recognition. The protein's recognition
    embedding responds to DNA shape features (groove width, roll, twist,
    etc.) at position j.
    Input: delta-shape features (shape change due to mutation).
    """

    def __init__(self, prot_dim: int, shape_dim: int, rank: int = 16):
        super().__init__()
        self.interaction = LowRankInteraction(prot_dim, shape_dim, rank)
        self.shape_proj = nn.Linear(shape_dim, shape_dim)
        self.norm = nn.LayerNorm(prot_dim)

    def forward(self, P: torch.Tensor, S_shape: torch.Tensor) -> torch.Tensor:
        """
        P: (N, prot_dim)
        S_shape: (N, shape_dim) — DNA shape delta features
        returns: (N,) shape recognition energy
        """
        P_normed = self.norm(P)
        S_proj = F.relu(self.shape_proj(S_shape))
        return self.interaction(P_normed, S_proj)


class ContextField(nn.Module):
    """
    R_context(i,j) = neighboring-position context dependence.
    Uses a small MLP over the concatenated protein neighborhood and
    DNA dinucleotide/context encoding.
    """

    def __init__(self, prot_dim: int, ctx_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(prot_dim + ctx_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1)
        )

    def forward(self, P: torch.Tensor, C_ctx: torch.Tensor) -> torch.Tensor:
        """
        P: (N, prot_dim)
        C_ctx: (N, ctx_dim)
        returns: (N,) context energy
        """
        x = torch.cat([P, C_ctx], dim=-1)
        return self.net(x).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Recognition Energy Field Model
# ─────────────────────────────────────────────────────────────────────────────

class RecognitionEnergyField(nn.Module):
    """
    Full Recognition Energy Field for ΔΔG prediction.

    Architecture:
        1. Protein branch: encodes WT and MUT protein chemistry + ESM features
        2. DNA branch: encodes base identity + shape features + context
        3. Contact attention: soft geometric weighting A_ij
        4. Field components: R_base + R_shape + R_context
        5. Field difference: ΔE = E_rec(WT) - E_rec(MUT)
        6. Uncertainty head: log-variance estimate
        7. Thermodynamic calibration: ΔΔG = a * ΔE + b

    The model produces a decomposed field for scientific interpretation.
    """

    def __init__(
        self,
        prot_in_dim: int = 20,    # protein physicochemistry dim
        dna_base_dim: int = 8,     # DNA base encoding dim
        shape_dim: int = 8,        # DNA shape feature dim
        ctx_dim: int = 16,         # Context encoding dim
        geo_dim: int = 4,          # Geometric feature dim for contact attention
        prot_hidden: int = 64,     # protein encoder hidden
        prot_latent: int = 32,     # protein latent dim P_i
        rank: int = 16,            # low-rank interaction rank
        esm_dim: int = 128,        # ESM embedding dim (0 = disabled)
        dropout: float = 0.1,
    ):
        super().__init__()
        self.prot_in_dim = prot_in_dim
        self.esm_dim = esm_dim
        self.rank = rank

        # ── Protein branch ──────────────────────────────────────────────────
        prot_input_total = prot_in_dim + esm_dim  # phys + esm
        self.protein_encoder_wt = nn.Sequential(
            nn.Linear(prot_input_total, prot_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(prot_hidden, prot_latent),
        )
        self.protein_encoder_mut = nn.Sequential(
            nn.Linear(prot_input_total, prot_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(prot_hidden, prot_latent),
        )
        # ΔP = P_mut - P_wt (mutation-induced change in protein embedding)
        # Additional delta encoder for non-linearity
        self.delta_encoder = nn.Sequential(
            nn.Linear(prot_latent * 2, prot_latent),
            nn.GELU(),
            nn.Linear(prot_latent, prot_latent),
        )

        # ── DNA branch ──────────────────────────────────────────────────────
        self.dna_base_encoder = nn.Sequential(
            nn.Linear(dna_base_dim, dna_base_dim * 2),
            nn.GELU(),
            nn.Linear(dna_base_dim * 2, dna_base_dim),
        )

        # ── Recognition field components ─────────────────────────────────────
        self.base_field = BaseReadoutField(prot_latent, dna_base_dim, rank)
        self.shape_field = ShapeReadoutField(prot_latent, shape_dim, rank)
        self.context_field = ContextField(prot_latent, ctx_dim)

        # ── Contact attention ────────────────────────────────────────────────
        self.contact_attention = ContactAttention(geo_dim)

        # ── Uncertainty head ─────────────────────────────────────────────────
        self.uncertainty_head = nn.Sequential(
            nn.Linear(prot_latent, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

        # ── Thermodynamic calibration ────────────────────────────────────────
        # ΔΔG = a * ΔE + b, initialized near identity
        self.calib_a = nn.Parameter(torch.ones(1))
        self.calib_b = nn.Parameter(torch.zeros(1))

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_protein(
        self, phys_wt: torch.Tensor, phys_mut: torch.Tensor,
        esm_wt: Optional[torch.Tensor], esm_mut: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            P_wt: (N, prot_latent) WT protein recognition embedding
            P_mut: (N, prot_latent) MUT protein recognition embedding
            delta_P: (N, prot_latent) mutation-induced embedding change
        """
        if esm_wt is not None:
            x_wt = torch.cat([phys_wt, esm_wt], dim=-1)
            x_mut = torch.cat([phys_mut, esm_mut], dim=-1)
        else:
            x_wt = phys_wt
            x_mut = phys_mut

        P_wt = self.protein_encoder_wt(x_wt)
        P_mut = self.protein_encoder_mut(x_mut)

        # Non-linear delta representation
        delta_P = self.delta_encoder(torch.cat([P_wt, P_mut], dim=-1))
        return P_wt, P_mut, delta_P

    def compute_recognition_field(
        self,
        P: torch.Tensor,         # (N, prot_latent) protein embedding
        Q_base: torch.Tensor,    # (N, dna_base_dim) DNA base encoding
        S_shape: torch.Tensor,   # (N, shape_dim) DNA shape features
        C_ctx: torch.Tensor,     # (N, ctx_dim) context encoding
        A: torch.Tensor,         # (N,) contact attention weights
    ) -> Dict[str, torch.Tensor]:
        """
        Computes R_base + R_shape + R_context, contact-weighted.
        Returns dict with component energies and total.
        """
        Q_base_enc = self.dna_base_encoder(Q_base)

        r_base = self.base_field(P, Q_base_enc)          # (N,)
        r_shape = self.shape_field(P, S_shape)            # (N,)
        r_ctx = self.context_field(P, C_ctx)              # (N,)

        r_total = r_base + r_shape + r_ctx                # (N,)

        # Contact-weighted total energy
        e_rec = A * r_total                               # (N,)

        return {
            'r_base': r_base,
            'r_shape': r_shape,
            'r_context': r_ctx,
            'r_total': r_total,
            'e_rec': e_rec,
        }

    def forward(
        self,
        phys_wt: torch.Tensor,      # (N, prot_in_dim) WT protein physics
        phys_mut: torch.Tensor,      # (N, prot_in_dim) MUT protein physics
        Q_base_wt: torch.Tensor,     # (N, dna_base_dim) WT DNA base
        Q_base_mut: torch.Tensor,    # (N, dna_base_dim) MUT DNA base
        S_shape_wt: torch.Tensor,    # (N, shape_dim) WT shape
        S_shape_mut: torch.Tensor,   # (N, shape_dim) MUT shape
        C_ctx: torch.Tensor,         # (N, ctx_dim) context (same for WT and MUT approx)
        geo: torch.Tensor,           # (N, geo_dim) geometric features for attention
        esm_wt: Optional[torch.Tensor] = None,   # (N, esm_dim)
        esm_mut: Optional[torch.Tensor] = None,  # (N, esm_dim)
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.
        Returns dict with:
            ddg_hat, delta_E, field_wt, field_mut, uncertainty, components
        """
        # ── Protein encoding ─────────────────────────────────────────────────
        P_wt, P_mut, delta_P = self.encode_protein(phys_wt, phys_mut, esm_wt, esm_mut)

        # ── Contact attention ─────────────────────────────────────────────────
        A = self.contact_attention(geo)  # (N,)

        # ── Field at WT state ─────────────────────────────────────────────────
        field_wt = self.compute_recognition_field(P_wt, Q_base_wt, S_shape_wt, C_ctx, A)

        # ── Field at MUT state ────────────────────────────────────────────────
        field_mut = self.compute_recognition_field(P_mut, Q_base_mut, S_shape_mut, C_ctx, A)

        # ── Field difference (WT - MUT) ───────────────────────────────────────
        delta_E = field_wt['e_rec'] - field_mut['e_rec']           # (N,)
        delta_base = field_wt['r_base'] - field_mut['r_base']      # (N,)
        delta_shape = field_wt['r_shape'] - field_mut['r_shape']   # (N,)
        delta_ctx = field_wt['r_context'] - field_mut['r_context'] # (N,)

        # ── Thermodynamic calibration ─────────────────────────────────────────
        ddg_hat = self.calib_a * delta_E + self.calib_b            # (N,)

        # ── Uncertainty ───────────────────────────────────────────────────────
        log_var = self.uncertainty_head(delta_P).squeeze(-1)        # (N,)
        uncertainty = torch.exp(0.5 * log_var)                     # std dev

        return {
            'ddg_hat': ddg_hat,
            'delta_E': delta_E,
            'delta_base': delta_base,
            'delta_shape': delta_shape,
            'delta_context': delta_ctx,
            'uncertainty': uncertainty,
            'log_var': log_var,
            'A': A,
            'P_wt': P_wt,
            'P_mut': P_mut,
            'delta_P': delta_P,
            'e_rec_wt': field_wt['e_rec'],
            'e_rec_mut': field_mut['e_rec'],
            'calib_a': self.calib_a,
            'calib_b': self.calib_b,
        }

    def get_field_heatmap(
        self, P_wt, P_mut, Q_base_wt, Q_base_mut, S_shape_wt, S_shape_mut, C_ctx, A
    ) -> Dict[str, np.ndarray]:
        """
        Returns WT, MUT, and delta recognition field as numpy arrays.
        """
        with torch.no_grad():
            Q_wt = self.dna_base_encoder(Q_base_wt)
            Q_mut = self.dna_base_encoder(Q_base_mut)

            r_base_wt = self.base_field.interaction(self.base_field.norm(P_wt), Q_wt).cpu().numpy()
            r_base_mut = self.base_field.interaction(self.base_field.norm(P_mut), Q_mut).cpu().numpy()

            r_shape_wt = self.shape_field.interaction(
                self.shape_field.norm(P_wt),
                F.relu(self.shape_field.shape_proj(S_shape_wt))
            ).cpu().numpy()
            r_shape_mut = self.shape_field.interaction(
                self.shape_field.norm(P_mut),
                F.relu(self.shape_field.shape_proj(S_shape_mut))
            ).cpu().numpy()

        return {
            'r_base_wt': r_base_wt,
            'r_base_mut': r_base_mut,
            'delta_base': r_base_wt - r_base_mut,
            'r_shape_wt': r_shape_wt,
            'r_shape_mut': r_shape_mut,
            'delta_shape': r_shape_wt - r_shape_mut,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Stage 28 Safety Gate
# ─────────────────────────────────────────────────────────────────────────────

class Stage28SafetyGate:
    """
    Enforces promotion decision.
    PROMOTE only if SSE < 1071.5328 and R² > 0.257947 (full precision).
    """
    CHAMP_R2 = 0.257947
    CHAMP_SSE = 1071.5328
    SST = 1444.0118

    def evaluate(
        self, y_true: np.ndarray, y_cand: np.ndarray, y_s26: np.ndarray
    ) -> Dict:
        def metrics(yt, yp):
            sse = float(np.sum((yt - yp) ** 2))
            r2 = float(1.0 - sse / self.SST)
            r = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-9 else 0.0
            mae = float(np.mean(np.abs(yt - yp)))
            rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
            return {'r2': r2, 'sse': sse, 'r': r, 'mae': mae, 'rmse': rmse}

        m_s26 = metrics(y_true, y_s26)
        m_cand = metrics(y_true, y_cand)
        m_cand['delta_r2'] = m_cand['r2'] - m_s26['r2']
        m_cand['delta_sse'] = m_cand['sse'] - m_s26['sse']

        is_promoted = (m_cand['sse'] < self.CHAMP_SSE) and (m_cand['r2'] > self.CHAMP_R2)
        verdict = 'PROMOTE STAGE28' if is_promoted else 'KEEP STAGE26 CHAMPION'

        if is_promoted:
            y_delivered = y_cand.copy()
        else:
            y_delivered = y_s26.copy()

        return {
            'working_champion': m_s26,
            'candidate_raw': m_cand,
            'is_promoted': is_promoted,
            'verdict': verdict,
            'delivery': {
                'predictions': y_delivered,
                'source': 'STAGE28_CANDIDATE' if is_promoted else 'STAGE26_CHAMPION',
            }
        }

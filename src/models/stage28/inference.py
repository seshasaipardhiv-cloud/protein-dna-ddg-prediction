"""
Stage 28 — Inference Engine
============================
Assembles all Stage 28 model components and runs full pipeline:

    1. Feature extraction from dataframes (train/bench)
    2. Normalization / scaling
    3. Model forward pass
    4. Thermodynamic calibration
    5. 5-fold OOF prediction
    6. Benchmark ensemble prediction

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT (positive = destabilizing)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, Optional, List
import pandas as pd

# Stage 28 model imports
from src.models.stage28.protein_encoder import (
    ProteinBranchEncoder,
    extract_protein_features,
    extract_esm_features,
    extract_geo_features,
    extract_wt_aa_phys,
    extract_mut_aa_phys,
    PROTEIN_FEATURE_COLS, N_PROTEIN_FEATURES, N_ESM, N_GEO,
)
from src.models.stage28.dna_encoder import (
    DNABranchEncoder,
    extract_dna_shape_features,
    extract_dna_context_features,
    extract_dna_base_encoding,
    DNA_BASE_TOTAL_DIM, N_DNA_SHAPE, N_DNA_CTX,
)
from src.models.stage28.recognition_field import (
    RecognitionEnergyField,
    Stage28SafetyGate,
)


# ─────────────────────────────────────────────────────────────────────────────
# Feature bundle: all inputs for Stage 28 model
# ─────────────────────────────────────────────────────────────────────────────

class Stage28FeatureBundle:
    """
    Holds all feature arrays extracted from a dataframe for Stage 28.
    """
    def __init__(
        self,
        phys_wt: np.ndarray,         # (N, 6) WT amino acid physicochemistry
        phys_mut: np.ndarray,         # (N, 6) MUT amino acid physicochemistry
        delta_features: np.ndarray,   # (N, N_PROTEIN_FEATURES) structural delta
        esm_features: np.ndarray,     # (N, N_ESM) ESM features
        geo_features: np.ndarray,     # (N, N_GEO) geometric features
        dna_base_wt: np.ndarray,      # (N, DNA_BASE_TOTAL_DIM) WT DNA
        dna_base_mut: np.ndarray,     # (N, DNA_BASE_TOTAL_DIM) MUT DNA
        dna_shape_wt: np.ndarray,     # (N, N_DNA_SHAPE) WT DNA shape
        dna_shape_mut: np.ndarray,    # (N, N_DNA_SHAPE) MUT DNA shape
        dna_ctx: np.ndarray,          # (N, N_DNA_CTX) context
        y: Optional[np.ndarray] = None,  # (N,) labels
    ):
        self.phys_wt = phys_wt
        self.phys_mut = phys_mut
        self.delta_features = delta_features
        self.esm_features = esm_features
        self.geo_features = geo_features
        self.dna_base_wt = dna_base_wt
        self.dna_base_mut = dna_base_mut
        self.dna_shape_wt = dna_shape_wt
        self.dna_shape_mut = dna_shape_mut
        self.dna_ctx = dna_ctx
        self.y = y
        self.N = len(phys_wt)


def extract_features(df: pd.DataFrame, fill_missing: float = 0.0) -> Stage28FeatureBundle:
    """
    Extract all Stage 28 features from a dataframe.
    """
    phys_wt = extract_wt_aa_phys(df)           # (N, 6)
    phys_mut = extract_mut_aa_phys(df)          # (N, 6)
    delta_features = extract_protein_features(df, fill_missing)  # (N, 29)
    esm_features = extract_esm_features(df, fill_missing)        # (N, 128)
    geo_features = extract_geo_features(df, fill_missing)        # (N, 4)

    # DNA features: for protein mutations, WT and MUT DNA are the same.
    # Shape at position is the same; shape change is zero.
    dna_full = extract_dna_base_encoding(df, fill_missing)       # (N, 16)
    dna_base_wt = dna_full[:, :DNA_BASE_TOTAL_DIM]               # (N, 8)
    dna_base_mut = dna_full[:, :DNA_BASE_TOTAL_DIM]              # same (protein mut)

    dna_shape = extract_dna_shape_features(df, fill_missing)     # (N, 8)
    dna_shape_wt = dna_shape                                     # WT shape
    dna_shape_mut = dna_shape.copy()                             # MUT shape (same for prot mut)
    dna_ctx = extract_dna_context_features(df, fill_missing)     # (N, 16)

    y = None
    if 'normalized_ddg_median' in df.columns:
        y = df['normalized_ddg_median'].values.astype(np.float64)

    return Stage28FeatureBundle(
        phys_wt=phys_wt,
        phys_mut=phys_mut,
        delta_features=delta_features,
        esm_features=esm_features,
        geo_features=geo_features,
        dna_base_wt=dna_base_wt,
        dna_base_mut=dna_base_mut,
        dna_shape_wt=dna_shape_wt,
        dna_shape_mut=dna_shape_mut,
        dna_ctx=dna_ctx,
        y=y,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Feature Scaler (fits on train, applies to bench)
# ─────────────────────────────────────────────────────────────────────────────

class Stage28FeatureScaler:
    """
    Scales continuous features. One-hot and binary features are not scaled.
    """
    def __init__(self):
        self.scalers: Dict[str, StandardScaler] = {}

    def fit_transform(self, bundle: Stage28FeatureBundle) -> Stage28FeatureBundle:
        """Fit scalers on training data and transform."""
        keys = ['delta_features', 'esm_features', 'geo_features',
                'dna_shape_wt', 'dna_shape_mut', 'dna_ctx',
                'dna_base_wt', 'dna_base_mut']
        for key in keys:
            arr = getattr(bundle, key)
            scaler = StandardScaler()
            scaled = scaler.fit_transform(arr)
            self.scalers[key] = scaler
            setattr(bundle, key, scaled.astype(np.float32))
        return bundle

    def transform(self, bundle: Stage28FeatureBundle) -> Stage28FeatureBundle:
        """Apply previously fit scalers."""
        for key, scaler in self.scalers.items():
            arr = getattr(bundle, key)
            scaled = scaler.transform(arr)
            setattr(bundle, key, scaled.astype(np.float32))
        return bundle


# ─────────────────────────────────────────────────────────────────────────────
# Full Stage 28 Model (wraps protein + DNA encoders + recognition field)
# ─────────────────────────────────────────────────────────────────────────────

class Stage28Model(nn.Module):
    """
    Full Stage 28 Recognition Energy Field model.
    
    Components:
        ProteinBranchEncoder: encodes WT/MUT protein residue state
        DNABranchEncoder: encodes DNA base/shape/context
        RecognitionEnergyField: computes R(i,j) and ΔΔG
    """

    def __init__(
        self,
        prot_latent: int = 32,
        dna_shape_latent: int = 8,
        dna_ctx_latent: int = 16,
        rank: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.prot_latent = prot_latent

        # Protein encoder for WT state
        self.protein_enc_wt = ProteinBranchEncoder(
            prot_latent=prot_latent, dropout=dropout
        )
        # Protein encoder for MUT state (shared architecture, separate weights)
        self.protein_enc_mut = ProteinBranchEncoder(
            prot_latent=prot_latent, dropout=dropout
        )

        # DNA encoder
        self.dna_encoder = DNABranchEncoder(
            base_dim=DNA_BASE_TOTAL_DIM,
            shape_dim=N_DNA_SHAPE,
            ctx_dim=N_DNA_CTX,
            shape_latent=dna_shape_latent,
            ctx_latent=dna_ctx_latent,
        )

        # Recognition energy field
        self.field = RecognitionEnergyField(
            prot_in_dim=6,          # not used directly here (protein enc handles it)
            dna_base_dim=DNA_BASE_TOTAL_DIM,
            shape_dim=dna_shape_latent,
            ctx_dim=dna_ctx_latent,
            geo_dim=N_GEO,
            prot_hidden=0,          # protein encoding done in ProteinBranchEncoder
            prot_latent=prot_latent,
            rank=rank,
            esm_dim=0,              # ESM handled in ProteinBranchEncoder
            dropout=dropout,
        )

        # Override protein encoders in field with our dedicated encoders
        # We'll directly call the field's sub-modules with our encoders' output.
        # Rebuild relevant field modules to match actual dimensions.
        from src.models.stage28.recognition_field import (
            BaseReadoutField, ShapeReadoutField, ContextField, ContactAttention,
            LowRankInteraction
        )
        self.base_field = BaseReadoutField(prot_latent, DNA_BASE_TOTAL_DIM, rank)
        self.shape_field = ShapeReadoutField(prot_latent, dna_shape_latent, rank)
        self.context_field = ContextField(prot_latent, dna_ctx_latent)
        self.contact_attention = ContactAttention(N_GEO)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(prot_latent, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )
        # Delta projection
        self.delta_proj = nn.Sequential(
            nn.Linear(prot_latent * 2, prot_latent),
            nn.GELU(),
            nn.Linear(prot_latent, prot_latent),
        )
        # Thermodynamic calibration
        self.calib_a = nn.Parameter(torch.ones(1) * 0.5)
        self.calib_b = nn.Parameter(torch.zeros(1))
        # Stage26 residual blending parameter (bounded [0, 0.1])
        self.beta_raw = nn.Parameter(torch.tensor(-3.0))  # sigmoid -> ~0.05

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def beta(self) -> torch.Tensor:
        """Bounded calibration blend weight in [0.0, 0.1]."""
        return 0.1 * torch.sigmoid(self.beta_raw)

    def encode_protein_state(
        self,
        phys: torch.Tensor,          # (N, 6)
        delta_features: torch.Tensor, # (N, N_PROTEIN_FEATURES)
        esm: torch.Tensor,           # (N, N_ESM)
        is_wt: bool = True,
    ) -> torch.Tensor:
        """Encode a protein state (WT or MUT) into recognition embedding."""
        if is_wt:
            return self.protein_enc_wt(phys, delta_features, esm)
        else:
            return self.protein_enc_mut(phys, delta_features, esm)

    def forward(
        self,
        phys_wt: torch.Tensor,          # (N, 6)
        phys_mut: torch.Tensor,          # (N, 6)
        delta_features: torch.Tensor,    # (N, N_PROTEIN_FEATURES)
        esm: torch.Tensor,              # (N, N_ESM)
        dna_base_wt: torch.Tensor,      # (N, DNA_BASE_TOTAL_DIM)
        dna_base_mut: torch.Tensor,     # (N, DNA_BASE_TOTAL_DIM)
        dna_shape_wt: torch.Tensor,     # (N, N_DNA_SHAPE)
        dna_shape_mut: torch.Tensor,    # (N, N_DNA_SHAPE)
        dna_ctx: torch.Tensor,          # (N, N_DNA_CTX)
        geo: torch.Tensor,              # (N, N_GEO)
    ) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.
        Returns dict with ddg_hat, components, uncertainty.
        """
        # ── Protein encoding ──────────────────────────────────────────────────
        P_wt = self.encode_protein_state(phys_wt, delta_features, esm, is_wt=True)
        P_mut = self.encode_protein_state(phys_mut, delta_features, esm, is_wt=False)

        # Mutation-induced delta embedding (non-linear)
        delta_P = self.delta_proj(torch.cat([P_wt, P_mut], dim=-1))

        # ── DNA encoding ──────────────────────────────────────────────────────
        dna_wt = self.dna_encoder(dna_base_wt, dna_shape_wt, dna_ctx)
        dna_mut = self.dna_encoder(dna_base_mut, dna_shape_mut, dna_ctx)

        Q_base_wt = dna_wt['Q_base']
        Q_base_mut = dna_mut['Q_base']
        S_shape_wt = dna_wt['S_shape']
        S_shape_mut = dna_mut['S_shape']
        C_ctx = dna_wt['C_ctx']  # context is the same for WT/MUT DNA

        # ── Contact attention ─────────────────────────────────────────────────
        A = self.contact_attention(geo)  # (N,)

        # ── WT recognition field ──────────────────────────────────────────────
        r_base_wt = self.base_field(P_wt, Q_base_wt)
        r_shape_wt = self.shape_field(P_wt, S_shape_wt)
        r_ctx_wt = self.context_field(P_wt, C_ctx)
        e_wt = A * (r_base_wt + r_shape_wt + r_ctx_wt)

        # ── MUT recognition field ─────────────────────────────────────────────
        r_base_mut = self.base_field(P_mut, Q_base_mut)
        r_shape_mut = self.shape_field(P_mut, S_shape_mut)
        r_ctx_mut = self.context_field(P_mut, C_ctx)
        e_mut = A * (r_base_mut + r_shape_mut + r_ctx_mut)

        # ── Field difference (WT - MUT) ────────────────────────────────────────
        delta_E = e_wt - e_mut                                    # (N,)
        delta_base = r_base_wt - r_base_mut                      # (N,)
        delta_shape = r_shape_wt - r_shape_mut                   # (N,)
        delta_ctx = r_ctx_wt - r_ctx_mut                         # (N,)

        # ── Thermodynamic calibration ──────────────────────────────────────────
        ddg_hat = self.calib_a * delta_E + self.calib_b          # (N,)

        # ── Uncertainty ────────────────────────────────────────────────────────
        log_var = self.uncertainty_head(delta_P).squeeze(-1)     # (N,)
        uncertainty = torch.exp(0.5 * log_var.clamp(-4, 4))     # std dev

        return {
            'ddg_hat': ddg_hat,
            'delta_E': delta_E,
            'delta_base': delta_base,
            'delta_shape': delta_shape,
            'delta_context': delta_ctx,
            'e_wt': e_wt,
            'e_mut': e_mut,
            'uncertainty': uncertainty,
            'log_var': log_var,
            'A': A,
            'P_wt': P_wt,
            'P_mut': P_mut,
            'delta_P': delta_P,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Training loop for a single fold
# ─────────────────────────────────────────────────────────────────────────────

def train_single_fold(
    model: Stage28Model,
    bundle_train: Stage28FeatureBundle,
    bundle_val: Stage28FeatureBundle,
    n_epochs: int = 80,
    lr: float = 3e-4,
    batch_size: int = 128,
    weight_decay: float = 1e-4,
    uncertainty_weight: float = 0.1,
    device: str = 'cpu',
    seed: int = 42,
) -> Tuple[Stage28Model, Dict]:
    """
    Train Stage28Model for one fold.
    Returns trained model and training history.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    def bundle_to_tensors(bundle, device):
        return (
            torch.tensor(bundle.phys_wt, device=device, dtype=torch.float32),
            torch.tensor(bundle.phys_mut, device=device, dtype=torch.float32),
            torch.tensor(bundle.delta_features, device=device, dtype=torch.float32),
            torch.tensor(bundle.esm_features, device=device, dtype=torch.float32),
            torch.tensor(bundle.dna_base_wt, device=device, dtype=torch.float32),
            torch.tensor(bundle.dna_base_mut, device=device, dtype=torch.float32),
            torch.tensor(bundle.dna_shape_wt, device=device, dtype=torch.float32),
            torch.tensor(bundle.dna_shape_mut, device=device, dtype=torch.float32),
            torch.tensor(bundle.dna_ctx, device=device, dtype=torch.float32),
            torch.tensor(bundle.geo_features, device=device, dtype=torch.float32),
            torch.tensor(bundle.y, device=device, dtype=torch.float32) if bundle.y is not None else None,
        )

    tr_tensors = bundle_to_tensors(bundle_train, device)
    val_tensors = bundle_to_tensors(bundle_val, device)

    y_tr = tr_tensors[-1]
    n_tr = len(y_tr)

    # Create dataset (excluding y)
    tr_inputs = tr_tensors[:-1]
    ds = TensorDataset(*tr_inputs, y_tr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    history = {'train_loss': [], 'val_sse': []}
    best_val_sse = np.inf
    best_state = None

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0

        for batch in loader:
            *x_batch, y_batch = batch
            out = model(*x_batch)

            # Primary loss: MSE on ddg_hat
            residuals = y_batch - out['ddg_hat']
            mse_loss = (residuals ** 2).mean()

            # Uncertainty-aware loss (Gaussian NLL)
            log_var = out['log_var']
            nll_loss = (log_var + residuals.pow(2) * torch.exp(-log_var)).mean()

            loss = mse_loss + uncertainty_weight * nll_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item() * len(y_batch)

        scheduler.step()
        epoch_loss /= n_tr
        history['train_loss'].append(epoch_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            val_out = model(*val_tensors[:-1])
            y_val = val_tensors[-1]
            val_sse = float(((y_val - val_out['ddg_hat']) ** 2).sum().item())
            history['val_sse'].append(val_sse)

        if val_sse < best_val_sse:
            best_val_sse = val_sse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best
    if best_state is not None:
        model.load_state_dict(best_state)

    history['best_val_sse'] = best_val_sse
    return model.cpu(), history


def predict_from_bundle(
    model: Stage28Model,
    bundle: Stage28FeatureBundle,
    device: str = 'cpu',
    batch_size: int = 256,
) -> Dict[str, np.ndarray]:
    """
    Run inference on a feature bundle.
    Returns dict with ddg_hat, delta_E, uncertainty, and component predictions.
    """
    model = model.to(device)
    model.eval()

    n = bundle.N
    preds = {k: [] for k in ['ddg_hat', 'delta_E', 'delta_base', 'delta_shape', 'delta_context', 'uncertainty']}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        with torch.no_grad():
            out = model(
                torch.tensor(bundle.phys_wt[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.phys_mut[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.delta_features[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.esm_features[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.dna_base_wt[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.dna_base_mut[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.dna_shape_wt[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.dna_shape_mut[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.dna_ctx[start:end], device=device, dtype=torch.float32),
                torch.tensor(bundle.geo_features[start:end], device=device, dtype=torch.float32),
            )
        for k in preds:
            preds[k].append(out[k].cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in preds.items()}

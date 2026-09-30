"""
Stage 22 - Adaptive Pairwise Correction Field & Contextual Shrinkage
===================================================================
Implements:
  - ContextualAlphaGate: Maps context c_i -> alpha_i in [0.0, 0.30] centered around alpha_0 = 0.15
  - TwoStageShrinkageModel: Contextual reliability model alpha_i = 0.15 * clip(reliability_i, 0.0, 2.0)
  - AdaptiveStage22Predictor: Computes y_22 = y_champ + alpha_i * r_pairwise + beta * r_orth
  - Stage22SafetyGate: Circuit breaker against Stage 21 working champion (SSE = 1072.8873)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional, Dict

class ContextualAlphaGate:
    """
    Contextual Alpha Gate mapping feature vector c_i to correction strength:
      alpha_i = 0.15 + 0.15 * tanh(W @ c_i + b)
    Constrained strictly to [0.0, 0.30] and strongly shrunk toward 0.15 when
    contextual evidence is weak.
    """
    def __init__(self, in_dim: int, lambda_shrink: float = 0.1, lr: float = 0.01, epochs: int = 100):
        self.in_dim = in_dim
        self.lambda_shrink = lambda_shrink
        self.lr = lr
        self.epochs = epochs
        self.linear = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def fit(self, C: np.ndarray, r_pairwise: np.ndarray, r_champ: np.ndarray):
        """
        Fits gate weights to minimize residual error on training data:
          Loss = sum_i ( r_champ_i - alpha_i * r_pairwise_i )^2 + lambda * sum_i (alpha_i - 0.15)^2
        """
        C_t = torch.tensor(C, dtype=torch.float32)
        r_pw_t = torch.tensor(r_pairwise, dtype=torch.float32).view(-1, 1)
        r_ch_t = torch.tensor(r_champ, dtype=torch.float32).view(-1, 1)

        optimizer = optim.AdamW(self.linear.parameters(), lr=self.lr, weight_decay=1e-3)

        self.linear.train()
        for _ in range(self.epochs):
            optimizer.zero_grad()
            logits = self.linear(C_t)
            alpha = 0.15 + 0.15 * torch.tanh(logits)
            pred_correction = alpha * r_pw_t
            rec_loss = torch.mean((r_ch_t - pred_correction) ** 2)
            shrink_loss = self.lambda_shrink * torch.mean((alpha - 0.15) ** 2)
            loss = rec_loss + shrink_loss
            loss.backward()
            optimizer.step()

        return self

    def predict_alpha(self, C: np.ndarray) -> np.ndarray:
        self.linear.eval()
        with torch.no_grad():
            C_t = torch.tensor(C, dtype=torch.float32)
            logits = self.linear(C_t)
            alpha = 0.15 + 0.15 * torch.tanh(logits)
            alpha_np = alpha.cpu().numpy().ravel().astype(np.float32)
            return np.clip(alpha_np, 0.0, 0.30)

class TwoStageShrinkageModel:
    """
    Interpretable two-stage reliability model:
      alpha_i = 0.15 * reliability_i
      where reliability_i in [0.0, 2.0]
    """
    def __init__(self, in_dim: int, alpha_0: float = 0.15):
        self.in_dim = in_dim
        self.alpha_0 = alpha_0
        self.linear = nn.Linear(in_dim, 1)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def fit(self, C: np.ndarray, r_pairwise: np.ndarray, r_champ: np.ndarray, epochs: int = 100):
        C_t = torch.tensor(C, dtype=torch.float32)
        r_pw_t = torch.tensor(r_pairwise, dtype=torch.float32).view(-1, 1)
        r_ch_t = torch.tensor(r_champ, dtype=torch.float32).view(-1, 1)

        optimizer = optim.AdamW(self.linear.parameters(), lr=0.01, weight_decay=1e-3)
        self.linear.train()
        for _ in range(epochs):
            optimizer.zero_grad()
            rel = 1.0 + torch.tanh(self.linear(C_t)) # in [0, 2]
            alpha = self.alpha_0 * rel
            pred = alpha * r_pw_t
            loss = torch.mean((r_ch_t - pred) ** 2) + 0.05 * torch.mean((rel - 1.0) ** 2)
            loss.backward()
            optimizer.step()
        return self

    def predict_alpha(self, C: np.ndarray) -> np.ndarray:
        self.linear.eval()
        with torch.no_grad():
            C_t = torch.tensor(C, dtype=torch.float32)
            rel = 1.0 + torch.tanh(self.linear(C_t))
            alpha = self.alpha_0 * rel
            return np.clip(alpha.cpu().numpy().ravel().astype(np.float32), 0.0, 0.30)

class AdaptiveStage22Predictor:
    """
    Full Stage 22 Predictor:
      y_22 = y_champ + alpha_i * r_pairwise + beta * r_orth
    """
    def __init__(self, beta: float = 0.0):
        self.beta = float(beta)

    def predict(
        self,
        y_champ: np.ndarray,
        r_pairwise: np.ndarray,
        alpha: np.ndarray,
        r_orth: Optional[np.ndarray] = None
    ) -> np.ndarray:
        y_c = np.asarray(y_champ, dtype=np.float32)
        r_pw = np.asarray(r_pairwise, dtype=np.float32)
        a = np.asarray(alpha, dtype=np.float32)

        pred = y_c + a * r_pw
        if r_orth is not None and self.beta > 0.0:
            pred = pred + self.beta * np.asarray(r_orth, dtype=np.float32)

        return pred.astype(np.float32)

class Stage22SafetyGate:
    """
    Evaluates whether raw Stage 22 candidate strictly improves upon the Stage 21 working champion:
      Working Champion SSE: 1072.8873
    """
    def __init__(self, working_champion_sse: float = 1072.8873):
        self.working_champion_sse = working_champion_sse

    def evaluate(
        self,
        y_true: np.ndarray,
        y_cand: np.ndarray,
        y_s21_champ: np.ndarray
    ) -> Tuple[np.ndarray, float, bool]:
        cand_sse = float(np.sum((y_true - y_cand) ** 2))
        s21_sse = float(np.sum((y_true - y_s21_champ) ** 2))
        effective_baseline_sse = min(s21_sse, self.working_champion_sse)

        if cand_sse < effective_baseline_sse - 1e-4:
            return y_cand.astype(np.float32), 1.0, True
        else:
            return y_s21_champ.astype(np.float32), 0.0, False

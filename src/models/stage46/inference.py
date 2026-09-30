"""
Stage 46 - Inference Pipeline & Transport Orchestrator
Executes Stage 46 contact residual transport:
    y46 = y41 + delta
where delta is computed from the contact specialist and target-free gates.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Sequence, Tuple
from src.models.stage46 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE41_CHAMPION,
    compute_capital_r2, compute_metrics
)

class Stage46TransportPipeline:
    def __init__(
        self,
        specialist_model,
        beta: float = 0.25,
        gating_mode: str = "none",  # 'none', 'reliability', 'sqrt_reliability', 'soft_floor', 'domain', 'joint'
        rho: float = 0.5,
    ):
        self.specialist = specialist_model
        self.beta = float(beta)
        self.gating_mode = gating_mode
        self.rho = float(rho)

    def compute_gate(
        self,
        reliability: Optional[np.ndarray] = None,
        domain_support: Optional[np.ndarray] = None,
        n_samples: int = 0,
    ) -> np.ndarray:
        """Compute the combined target-free gate."""
        if self.gating_mode == "none":
            return np.ones(n_samples, dtype=np.float64)
        elif self.gating_mode == "reliability":
            return np.asarray(reliability, dtype=np.float64) if reliability is not None else np.ones(n_samples)
        elif self.gating_mode == "sqrt_reliability":
            r = np.asarray(reliability, dtype=np.float64) if reliability is not None else np.ones(n_samples)
            return np.sqrt(np.clip(r, 0.0, 1.0))
        elif self.gating_mode == "soft_floor":
            r = np.asarray(reliability, dtype=np.float64) if reliability is not None else np.ones(n_samples)
            return self.rho + (1.0 - self.rho) * r
        elif self.gating_mode == "domain":
            return np.asarray(domain_support, dtype=np.float64) if domain_support is not None else np.ones(n_samples)
        elif self.gating_mode == "joint":
            r = np.asarray(reliability, dtype=np.float64) if reliability is not None else np.ones(n_samples)
            d = np.asarray(domain_support, dtype=np.float64) if domain_support is not None else np.ones(n_samples)
            return r * d
        else:
            raise ValueError(f"Unknown gating_mode: {self.gating_mode}")

    def predict(
        self,
        y_s41: np.ndarray,
        X_contact: np.ndarray,
        reliability: Optional[np.ndarray] = None,
        domain_support: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate Stage 46 predictions:
            y46 = y41 + beta * gate * c_contact
        Returns (y46, delta, c_contact).
        """
        y_s41_arr = np.asarray(y_s41, dtype=np.float64)
        c_contact = self.specialist.predict(X_contact)
        gate = self.compute_gate(reliability, domain_support, len(y_s41_arr))
        delta = self.beta * gate * c_contact
        y46 = y_s41_arr + delta
        return y46, delta, c_contact

    def evaluate(
        self,
        y_true: np.ndarray,
        y_s41: np.ndarray,
        X_contact: np.ndarray,
        complex_ids: Optional[Sequence[str]] = None,
        reliability: Optional[np.ndarray] = None,
        domain_support: Optional[np.ndarray] = None,
        sst: Optional[float] = BENCHMARK_SST,
    ) -> Dict[str, Any]:
        """Evaluate full metrics and complex breakdown."""
        y_true_arr = np.asarray(y_true, dtype=np.float64)
        y_s41_arr = np.asarray(y_s41, dtype=np.float64)

        y46, delta, c_contact = self.predict(
            y_s41=y_s41_arr,
            X_contact=X_contact,
            reliability=reliability,
            domain_support=domain_support,
        )

        m46 = compute_metrics(y_true_arr, y46, sst=sst)
        m41 = compute_metrics(y_true_arr, y_s41_arr, sst=sst)

        delta_r2 = m46["r2"] - m41["r2"]
        delta_sse = m46["sse"] - m41["sse"]

        complex_stats = {}
        if complex_ids is not None:
            cids = np.asarray(complex_ids)
            unique_cids = np.unique(cids)
            improved = 0
            degraded = 0
            unchanged = 0
            delta_sses = []

            for cid in unique_cids:
                mask = (cids == cid)
                sse_base = np.sum((y_true_arr[mask] - y_s41_arr[mask]) ** 2)
                sse_cand = np.sum((y_true_arr[mask] - y46[mask]) ** 2)
                dsse = float(sse_cand - sse_base)
                delta_sses.append(dsse)
                if dsse < -1e-5:
                    improved += 1
                elif dsse > 1e-5:
                    degraded += 1
                else:
                    unchanged += 1

            complex_stats = {
                "n_complexes": len(unique_cids),
                "improved_complexes": improved,
                "degraded_complexes": degraded,
                "unchanged_complexes": unchanged,
                "pct_improved": 100.0 * improved / len(unique_cids) if len(unique_cids) > 0 else 0.0,
                "mean_delta_sse": float(np.mean(delta_sses)),
                "median_delta_sse": float(np.median(delta_sses)),
            }

        return {
            "y46": y46,
            "delta": delta,
            "c_contact": c_contact,
            "metrics": m46,
            "s41_metrics": m41,
            "delta_r2_vs_s41": delta_r2,
            "delta_sse_vs_s41": delta_sse,
            "complex_stats": complex_stats,
        }

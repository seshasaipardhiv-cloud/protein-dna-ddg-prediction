"""
Stage 41 - Inference Engine & Zero-Shot Evaluator
Provides the Stage41Model class for frozen inference on benchmark complexes.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from src.models.stage41 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE36_CHAMPION,
    compute_metrics, compute_capital_r2
)

class Stage41Model:
    """
    Stage 41 Core Inference Model:
      y_41 = y_36 + sum_k beta_k * c_k
    """
    def __init__(self, beta_vector=None, candidate_names=None):
        self.beta_vector = np.asarray(beta_vector, dtype=np.float64) if beta_vector is not None else np.array([])
        self.candidate_names = candidate_names or []

    def predict(self, y_s36, C_corrections):
        """
        Produce Stage 41 predictions.
        y_s36: (N,) base Stage 36 prediction
        C_corrections: (N, K) candidate corrections matrix
        """
        y_base = np.asarray(y_s36, dtype=np.float64)
        if len(self.beta_vector) == 0:
            return y_base
        
        C = np.asarray(C_corrections, dtype=np.float64)
        if C.ndim == 1:
            C = C[:, None]
            
        assert C.shape[1] == len(self.beta_vector), f"Mismatch: C has {C.shape[1]} cols, beta has {len(self.beta_vector)}"
        correction = C @ self.beta_vector
        return y_base + correction

    def evaluate_benchmark(self, y_true, y_s36, C_corrections, complex_ids=None):
        """
        Evaluate full benchmark performance and complex-level breakdowns.
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = self.predict(y_s36, C_corrections)
        metrics = compute_metrics(y_true, y_pred)
        
        # Stability metrics on correction
        correction = y_pred - y_s36
        stability = {
            "max_abs_correction": float(np.max(np.abs(correction))),
            "p95_abs_correction": float(np.percentile(np.abs(correction), 95)),
            "p99_abs_correction": float(np.percentile(np.abs(correction), 99)),
            "mean_abs_correction": float(np.mean(np.abs(correction))),
            "std_correction": float(np.std(correction)),
        }
        
        # Complex-level breakdown if complex_ids provided
        complex_results = {}
        if complex_ids is not None:
            unique_complexes = np.unique(complex_ids)
            improved = 0
            worsened = 0
            unchanged = 0
            complex_deltas = []
            
            for cid in unique_complexes:
                mask = (complex_ids == cid)
                sse_base = np.sum((y_true[mask] - y_s36[mask]) ** 2)
                sse_cand = np.sum((y_true[mask] - y_pred[mask]) ** 2)
                delta_sse = sse_cand - sse_base
                complex_deltas.append(delta_sse)
                
                if delta_sse < -1e-6:
                    improved += 1
                elif delta_sse > 1e-6:
                    worsened += 1
                else:
                    unchanged += 1
                    
            complex_results = {
                "n_complexes": len(unique_complexes),
                "improved_complexes": improved,
                "worsened_complexes": worsened,
                "unchanged_complexes": unchanged,
                "pct_improved": float(improved / len(unique_complexes) * 100),
                "median_delta_sse": float(np.median(complex_deltas)),
                "mean_delta_sse": float(np.mean(complex_deltas)),
                "min_delta_sse": float(np.min(complex_deltas)),
                "max_delta_sse": float(np.max(complex_deltas)),
            }
            
        return {
            "metrics": metrics,
            "delta_vs_stage36": {
                "delta_r2": metrics["r2"] - STAGE36_CHAMPION["R2"],
                "delta_sse": metrics["sse"] - STAGE36_CHAMPION["SSE"],
                "delta_mae": metrics["mae"] - STAGE36_CHAMPION["MAE"],
                "delta_rmse": metrics["rmse"] - STAGE36_CHAMPION["RMSE"],
                "delta_pearson_r": metrics["pearson_r"] - STAGE36_CHAMPION["Pearson_r"],
            },
            "stability": stability,
            "complex_analysis": complex_results,
            "y_pred": y_pred,
            "correction": correction,
        }

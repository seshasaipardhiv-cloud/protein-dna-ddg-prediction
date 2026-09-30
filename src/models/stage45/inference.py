"""
Stage 45 - Inference Pipeline & Candidate Orchestrator
Executes zero-shot benchmark transfer and OOF evaluation under strict constraints:
  - Frozen Stage 41 champion base
  - Frozen Official PDA-MutPred model
  - Strict protein mutation gating (zero DNA correction)
  - Zero benchmark tuning
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Sequence
from src.models.stage45 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE41_CHAMPION,
    compute_capital_r2, compute_metrics
)
from src.models.stage45.protein_mask import build_protein_mask, apply_protein_gating
from src.models.stage45.residual_transport import ResidualTransportModel

class Stage45InferenceEngine:
    def __init__(self, transport_model: ResidualTransportModel):
        self.model = transport_model

    def evaluate(
        self,
        y_true: np.ndarray,
        y_s41: np.ndarray,
        y_pda: np.ndarray,
        mutation_ids: Sequence[str],
        complex_ids: Optional[Sequence[str]] = None,
        reliability: Optional[np.ndarray] = None,
        sst: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate full dataset, partitioned by Protein vs DNA, and complex breakdown.
        """
        y_true = np.asarray(y_true, dtype=np.float64)
        y_s41 = np.asarray(y_s41, dtype=np.float64)
        y_pda = np.asarray(y_pda, dtype=np.float64)
        
        is_protein = build_protein_mask(mutation_ids)
        y_pred, delta = self.model.predict(
            y_s41=y_s41,
            y_pda=y_pda,
            is_protein=is_protein,
            reliability=reliability
        )

        overall_metrics = compute_metrics(y_true, y_pred, sst=sst)
        s41_metrics = compute_metrics(y_true, y_s41, sst=sst)

        delta_r2 = overall_metrics["r2"] - s41_metrics["r2"]
        delta_sse = overall_metrics["sse"] - s41_metrics["sse"]

        # Stratified metrics
        prot_metrics = compute_metrics(y_true[is_protein], y_pred[is_protein]) if np.sum(is_protein) > 0 else {}
        prot_s41 = compute_metrics(y_true[is_protein], y_s41[is_protein]) if np.sum(is_protein) > 0 else {}

        dna_metrics = compute_metrics(y_true[~is_protein], y_pred[~is_protein]) if np.sum(~is_protein) > 0 else {}
        dna_s41 = compute_metrics(y_true[~is_protein], y_s41[~is_protein]) if np.sum(~is_protein) > 0 else {}

        # Complex level breakdown if complex_ids given
        complex_analysis = {}
        if complex_ids is not None:
            cids = np.asarray(complex_ids)
            unique_cids = np.unique(cids)
            improved = 0
            degraded = 0
            unchanged = 0
            delta_sses = []
            
            for cid in unique_cids:
                mask = (cids == cid)
                sse_s41 = np.sum((y_true[mask] - y_s41[mask]) ** 2)
                sse_s45 = np.sum((y_true[mask] - y_pred[mask]) ** 2)
                dsse = float(sse_s45 - sse_s41)
                delta_sses.append(dsse)
                if dsse < -1e-5:
                    improved += 1
                elif dsse > 1e-5:
                    degraded += 1
                else:
                    unchanged += 1

            complex_analysis = {
                "n_complexes": len(unique_cids),
                "improved_complexes": improved,
                "degraded_complexes": degraded,
                "unchanged_complexes": unchanged,
                "mean_delta_sse": float(np.mean(delta_sses)),
                "median_delta_sse": float(np.median(delta_sses)),
                "min_delta_sse": float(np.min(delta_sses)),
                "max_delta_sse": float(np.max(delta_sses)),
            }

        return {
            "y_pred": y_pred,
            "delta": delta,
            "is_protein": is_protein,
            "overall_metrics": overall_metrics,
            "s41_metrics": s41_metrics,
            "delta_r2": delta_r2,
            "delta_sse": delta_sse,
            "protein_metrics": prot_metrics,
            "protein_s41_metrics": prot_s41,
            "dna_metrics": dna_metrics,
            "dna_s41_metrics": dna_s41,
            "complex_analysis": complex_analysis,
        }

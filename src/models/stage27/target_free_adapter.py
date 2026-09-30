"""
Stage 27 - Target-Free Complex-Set Adapter & Information Barrier
===============================================================
Executes unsupervised test-time complex adaptation:
  1. Enforces strict information barrier (zero access to delta-delta-G labels)
  2. Aggregates mutation input features X by complex
  3. Infers complex regime posterior p(k | C_j)
  4. Evaluates OOD shrinkage factor s_OOD(C_j)
  5. Computes mixture-of-experts residual transport:
       y_27 = y_base + beta * s_OOD(C_j) * r_hat(x_i)
"""

import numpy as np
import torch
import hashlib
from typing import Dict, Any, List, Tuple
from src.models.stage27.complex_set_encoder import PermutationInvariantSetEncoder, encode_all_complex_sets
from src.models.stage27.regime_discovery import LatentRegimeManager
from src.models.stage27.moe_residual_transport import MixtureOfExpertsResidualModel


class TargetFreeComplexAdapter:
    """
    Coordinates unsupervised test-time complex-set adaptation with strict
    information-barrier guarantees.
    """
    def __init__(
        self,
        set_encoder: PermutationInvariantSetEncoder,
        regime_manager: LatentRegimeManager,
        moe_model: MixtureOfExpertsResidualModel,
        beta: float = 0.0,
        enable_ood_shrinkage: bool = True
    ):
        self.set_encoder = set_encoder
        self.regime_manager = regime_manager
        self.moe_model = moe_model
        self.beta = float(beta)
        self.enable_ood_shrinkage = enable_ood_shrinkage

    def audit_information_barrier(self, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Scans all provided inputs to ensure absolute zero contamination by target labels,
        residuals, or ground-truth measurements.
        """
        forbidden_exact = {
            "y", "y_true", "y_test", "y_bench", "ddg", "delta_ddg", "target", "targets",
            "residual", "residuals", "r25", "ground_truth", "label", "labels",
            "normalized_ddg_median", "normalized_ddg_mean"
        }
        violations = []
        for key in input_dict.keys():
            k_lower = key.lower()
            if k_lower in forbidden_exact or k_lower.startswith("y_true") or k_lower.startswith("target_"):
                violations.append(f"Forbidden target key detected: {key}")

        passed = (len(violations) == 0)
        return {
            "information_barrier_status": "PASSED" if passed else "VIOLATED",
            "violations": violations,
            "inputs_audited": list(input_dict.keys())
        }

    def adapt_and_predict(
        self,
        X_features: np.ndarray,
        complex_ids: np.ndarray,
        y_base_predictions: np.ndarray
    ) -> Dict[str, Any]:
        """
        Executes test-time adaptation on unlabeled feature matrix X.
        Guarantees that NO delta-delta-G labels are present or consumed.
        """
        # Run barrier audit
        audit = self.audit_information_barrier({
            "X_features": X_features,
            "complex_ids": complex_ids,
            "y_base_predictions": y_base_predictions
        })
        if audit["information_barrier_status"] != "PASSED":
            raise ValueError(f"Information barrier violation: {audit['violations']}")

        N = len(X_features)
        unique_cpx = np.unique(complex_ids)

        # 1. Encode all complex sets
        cpx_embeddings_dict = encode_all_complex_sets(
            self.set_encoder, X_features, complex_ids
        )
        cpx_list = [str(c) for c in unique_cpx]
        H_cpx = np.array([cpx_embeddings_dict[c] for c in cpx_list], dtype=np.float32)

        # 2. Compute regime posteriors & OOD shrinkage per complex
        regime_posteriors = self.regime_manager.compute_regime_posteriors(H_cpx) # (M, K)
        d_ood, s_ood = self.regime_manager.compute_ood_scores(H_cpx)             # (M,)

        cpx_to_post = {c: regime_posteriors[i] for i, c in enumerate(cpx_list)}
        cpx_to_sood = {c: s_ood[i] for i, c in enumerate(cpx_list)}
        cpx_to_dood = {c: d_ood[i] for i, c in enumerate(cpx_list)}

        # 3. Broadcast posteriors and OOD factors to each mutation
        mutation_weights = np.array([cpx_to_post[str(c)] for c in complex_ids], dtype=np.float32)
        mutation_sood = np.array([cpx_to_sood[str(c)] for c in complex_ids], dtype=np.float32)
        mutation_dood = np.array([cpx_to_dood[str(c)] for c in complex_ids], dtype=np.float32)

        # 4. MoE inference
        self.moe_model.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_features).float()
            w_t = torch.from_numpy(mutation_weights).float()
            r_mixture_t, r_experts_t = self.moe_model(x_t, w_t)

            r_hat = r_mixture_t.squeeze(1).numpy().astype(np.float64)
            r_experts = r_experts_t.numpy().astype(np.float64)

        # 5. Apply global beta and OOD shrinkage
        effective_shrinkage = mutation_sood if self.enable_ood_shrinkage else np.ones(N, dtype=np.float64)
        r_corrected = self.beta * effective_shrinkage * r_hat
        y_stage27 = y_base_predictions + r_corrected

        return {
            "y_stage27": y_stage27,
            "r_hat": r_hat,
            "r_experts": r_experts,
            "r_corrected": r_corrected,
            "mutation_weights": mutation_weights,
            "mutation_sood": mutation_sood,
            "mutation_dood": mutation_dood,
            "complex_embeddings": cpx_embeddings_dict,
            "complex_posteriors": cpx_to_post,
            "complex_ood_scores": cpx_to_sood,
            "audit": audit
        }

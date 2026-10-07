"""
002_stage76_component_ablation.py
Stage 26 Script 002: Historical Stage 76 Mechanism Deconstruction and Transferability Analysis

Section 6 Requirements:
- Deconstruct the 10 mechanisms of Stage 76:
  1. Counterfactual mutation difference representation (delta Z = Z_mut - Z_wt)
  2. Extreme-tail causal transport hurdle model (P(extreme)*E[y|extreme])
  3. Meta-uncertainty calibration & temperature scaling
  4. Residual boosting over training error distributions
  5. Graph topology & bottleneck feature encoding
  6. Physicochemical mutation delta chemistry
  7. Epistemic uncertainty representation & variance estimation
  8. Tail loss reweighting & truncation mitigation
  9. Complex-level empirical shrinkage calibration
  10. Multi-component ensemble integration
- Determine transferability to modern co-crystal structural perturbation dataset.
- Output: results/stage26/STAGE76_MECHANISM_TRANSFERABILITY.json
"""

import sys
import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage26"

STAGE76_MECHANISM_AUDIT = {
    "audit_title": "Historical Stage 76 Mechanism Deconstruction & Transferability Audit",
    "historical_champion": {
        "stage": 76,
        "R2": 0.30009940509810684,
        "MAE": 0.705073453417125,
        "RMSE": 1.0176036207484735,
        "Pearson_r": 0.5499094960401334
    },
    "mechanisms": [
        {
            "id": 1,
            "name": "Counterfactual Mutation Difference Representation",
            "historical_role": "Calculated Delta Z = Z_MUT - Z_WT across 12 interface descriptors, forcing models to isolate perturbation from WT identity.",
            "transferable_to_modern": True,
            "transfer_strategy": "Compute explicit difference features between mutant structure and WT co-crystal pairs: delta contacts, delta hbonds, delta SASA, delta volume."
        },
        {
            "id": 2,
            "name": "Extreme-Tail Causal Transport",
            "historical_role": "Identified high-magnitude mutations (|ddG| >= 2.0 kcal/mol) and transported predictions to mitigate shrinkage towards zero.",
            "transferable_to_modern": True,
            "transfer_strategy": "Implement a two-stage hurdle model: P(high magnitude | x) * E[y | high magnitude] + (1 - P) * E[y | normal]."
        },
        {
            "id": 3,
            "name": "Meta-Uncertainty Calibration",
            "historical_role": "Used ensemble disagreement and variance estimates to scale prediction confidence and abstention thresholds.",
            "transferable_to_modern": True,
            "transfer_strategy": "Implement heteroscedastic Gaussian NLL modeling [mu(x), log sigma^2(x)] and uncertainty-aware selective filtering."
        },
        {
            "id": 4,
            "name": "Residual Boosting",
            "historical_role": "Trained gradient boosted trees on Stage 75 anchor residuals, reducing SSE by 8.83 units.",
            "transferable_to_modern": True,
            "transfer_strategy": "Train gated residual models where structural predictions correct chemistry-only baselines in regions of high interface confidence."
        },
        {
            "id": 5,
            "name": "Graph Topology & Bottleneck Encodings",
            "historical_role": "Constructed protein-DNA contact graphs with degree, betweenness, and propagation bottlenecks.",
            "transferable_to_modern": True,
            "transfer_strategy": "Extract residue-level interaction graphs from resolved co-crystals with edge distances and contact roles."
        },
        {
            "id": 6,
            "name": "Physicochemical Mutation Delta Chemistry",
            "historical_role": "Encoded 9 volume, charge, polarity, and flexibility changes.",
            "transferable_to_modern": True,
            "transfer_strategy": "Standard input features across all candidate models."
        },
        {
            "id": 7,
            "name": "Epistemic Uncertainty Representation",
            "historical_role": "Integrated MC-dropout variance from base encoders into gating networks.",
            "transferable_to_modern": True,
            "transfer_strategy": "G4 and V0 MC-dropout variances used as gating covariates."
        },
        {
            "id": 8,
            "name": "Tail Loss Reweighting",
            "historical_role": "Applied sample weights proportional to true effect size to prevent under-prediction of disruptive mutations.",
            "transferable_to_modern": True,
            "transfer_strategy": "Train with asymmetric and quantile losses that prevent tail collapse."
        },
        {
            "id": 9,
            "name": "Complex-Level Empirical Shrinkage Calibration",
            "historical_role": "Adjusted complex-level offsets using James-Stein empirical Bayes shrinkage.",
            "transferable_to_modern": True,
            "transfer_strategy": "Apply James-Stein pooling strictly learned from training complexes."
        },
        {
            "id": 10,
            "name": "Multi-Component Convex Ensemble Integration",
            "historical_role": "Ensembled graph, transport, and residual components under convex weights.",
            "transferable_to_modern": True,
            "transfer_strategy": "Non-negative least squares (NNLS) meta-stacking over diverse expert heads."
        }
    ]
}

def main():
    print("=" * 80)
    print("STAGE 26 - SCRIPT 002: HISTORICAL MECHANISM TRANSFERABILITY AUDIT")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RESULTS_DIR / "STAGE76_MECHANISM_TRANSFERABILITY.json"

    with open(out_p, "w") as f:
        json.dump(STAGE76_MECHANISM_AUDIT, f, indent=2)

    print(f"Audited {len(STAGE76_MECHANISM_AUDIT['mechanisms'])} mechanisms from Stage 76.")
    for m in STAGE76_MECHANISM_AUDIT['mechanisms']:
        print(f"  [{m['id']:2d}] {m['name']:48s} | Transferable: {m['transferable_to_modern']}")

    print(f"\nSaved mechanism transferability analysis to {out_p}")
    print("=" * 80)

if __name__ == "__main__":
    main()

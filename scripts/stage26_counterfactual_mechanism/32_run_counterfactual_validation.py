"""
Stage 26 - Step 32: Run Counterfactual Validation & Model Intervention Attributions
==================================================================================
Computes model intervention attributions across the six physical mechanism specialists:
  C_k = y_hat(full) - y_hat(without specialist k)
for:
  - C_elec  (electrostatic)
  - C_hbond (hydrogen bonding)
  - C_pack  (packing / sterics)
  - C_stack (aromatic stacking)
  - C_solv  (solvation / exposure)
  - C_conf  (conformation / strain)
Evaluates attribution consistency and saves:
  - results/stage26/stage26_counterfactuals.csv
  - results/stage26/stage26_attributions.csv
"""

import os
import sys
import torch
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.counterfactual_engine import CounterfactualDeleter, CounterfactualConsistencyEvaluator, MECHANISM_KEYS
from src.models.stage26.invariant_mechanism_learner import InvariantMechanismModel

def run_counterfactual_validation():
    print("=" * 80)
    print("STAGE 26 - STEP 32: RUN COUNTERFACTUAL VALIDATION & ATTRIBUTIONS")
    print("=" * 80)

    # Load benchmark inputs
    sig_data = np.load("data/stage26/mechanism_signatures.npz")
    proto_data = np.load("data/stage26/mechanism_prototypes.npz")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    z_mech = sig_data['z_mech_bench']  # (976, 48)
    sims = proto_data['proto_sims_bench']
    partner = np.ones((len(z_mech), 1), dtype=np.float32)
    X_bench = np.hstack([z_mech, sims, partner]).astype(np.float32)

    # Load ensemble
    models = []
    for k in range(5):
        m = InvariantMechanismModel(in_dim=61, latent_dim=32, n_complexes=232, n_assays=7)
        m.load_state_dict(torch.load(f"models/stage26/stage26_fold{k}.pt"))
        m.eval()
        models.append(m)

    def pred_fn(z_block):
        # z_block is (N, 48)
        X_sub = np.hstack([z_block, sims, partner]).astype(np.float32)
        with torch.no_grad():
            preds = [m.predict_residual(torch.from_numpy(X_sub)).squeeze(1).numpy() for m in models]
        return np.mean(preds, axis=0)

    deleter = CounterfactualDeleter(specialist_dim=8)
    attributions = deleter.compute_attributions(pred_fn, z_mech)

    y_full = pred_fn(z_mech)
    evaluator = CounterfactualConsistencyEvaluator()
    consistency = evaluator.evaluate(attributions, y_full)

    print("Counterfactual Mechanism Intervention Attributions (N=976):")
    summary_rows = []
    for k in MECHANISM_KEYS:
        arr = attributions[f"C_{k}"]
        mean_val = float(np.mean(arr))
        median_val = float(np.median(arr))
        std_val = float(np.std(arr))
        sign_cons = float(np.mean(np.sign(arr) == np.sign(y_full)))
        print(f"  Specialist [{k:<5}] : Mean={mean_val:+.4f}, Median={median_val:+.4f}, Std={std_val:.4f}, Sign Match={sign_cons*100:.1f}%")
        summary_rows.append({
            "mechanism": k,
            "mean_attribution": mean_val,
            "median_attribution": median_val,
            "std_attribution": std_val,
            "sign_consistency": sign_cons
        })

    print(f"\nCounterfactual Consistency Metrics:")
    print(f"  Sum Attribution vs Residual Correlation : {consistency['attribution_residual_correlation']:.4f}")
    print(f"  Mean Absolute Reconstruction Error      : {consistency['mean_absolute_reconstruction_error']:.4f}")

    os.makedirs("results/stage26", exist_ok=True)

    # Save summary table
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv("results/stage26/stage26_counterfactuals.csv", index=False)

    # Save per-mutation attribution vectors
    df_attr = pd.DataFrame({
        "mutation_key": df_bench['canonical_mutation_key'],
        "pdb_id": df_bench['pdb_id'],
        "y_hat_residual": y_full,
        **attributions
    })
    df_attr.to_csv("results/stage26/stage26_attributions.csv", index=False)

    print(f"Exported results/stage26/stage26_counterfactuals.csv and stage26_attributions.csv")
    print("Step 32 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_counterfactual_validation()

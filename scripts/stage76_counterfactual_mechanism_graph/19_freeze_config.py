"""
Stage 76 - Script 19: Cryptographic Governance Freeze & Parameter Freezing
Locks down the complete Stage 76 configuration prior to benchmark evaluation:
  - Architecture definitions and dimensions
  - Model hyperparameters, loss weights, tensor ranks, correction caps
  - SHA-256 cryptographic hashes of all input features, scripts, and dev outputs
Outputs:
  results/stage76/STAGE76_FROZEN_CONFIG.json
"""
import os
import json
import hashlib

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 76 - Step 19: Cryptographic Governance Freeze ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Input and artifact hashes
    critical_files = [
        "results/stage75/STAGE75_PREDICTIONS.csv",
        "results/stage75/STAGE75_OOF_PREDICTIONS.csv",
        "results/stage76/stage76_governance.json",
        "results/stage76/stage76_forensic_audit.json",
        "results/stage76/stage76_wt_mut_graphs.npz",
        "results/stage76/stage76_graph_delta_dev.parquet",
        "results/stage76/stage76_graph_delta_bench.parquet",
        "results/stage76/stage76_graph_bottleneck_dev.parquet",
        "results/stage76/stage76_graph_bottleneck_bench.parquet",
        "results/stage76/stage76_mechanism_encoder.npz",
        "results/stage76/stage76_extreme_transport_dev.parquet",
        "results/stage76/stage76_extreme_transport_bench.parquet",
        "results/stage76/stage76_counterfactual_dev.parquet",
        "results/stage76/stage76_counterfactual_bench.parquet",
        "results/stage76/stage76_interaction_tensor.npz",
        "results/stage76/stage76_contrastive_embedding.npz",
        "results/stage76/stage76_residual_boost_dev.parquet",
        "results/stage76/stage76_residual_boost_bench.parquet",
        "results/stage76/stage76_meta_uncertainty.npy",
        "results/stage76/stage76_confidence_dev.npy",
        "results/stage76/stage76_confidence_bench.npy",
        "results/stage76/stage76_ood_dev.npy",
        "results/stage76/stage76_ood_bench.npy",
        "results/stage76/stage76_c76_dev.npy",
        "results/stage76/stage76_c76_bench.npy"
    ]
    
    file_hashes = {}
    for fp in critical_files:
        h = compute_sha256(fp)
        file_hashes[fp] = h
        print(f"  {fp:<60s} : {h[:12] if h else 'MISSING'}")
        
    # 2. Frozen Configuration Specification
    frozen_config = {
        "stage": 76,
        "system_name": "Stage 76 Counterfactual Mechanism Graph + Extreme-Tail Causal Transport + Meta-Uncertainty Calibration + Stage 75 Residual Boost",
        "frozen_anchor": {
            "baseline": "Stage 75",
            "samples": 976,
            "complexes": 93,
            "sst": 1444.0118,
            "stage75_benchmark_sse": 1014.5292,
            "stage75_benchmark_r2": 0.297423,
            "stage73_benchmark_sse": 1015.6695,
            "stage66_benchmark_sse": 1019.7787
        },
        "target_requirements": {
            "target_capital_r2": 0.400000,
            "target_maximum_sse": 866.4071,
            "gap_to_recover": 148.1221
        },
        "architectural_parameters": {
            "graph_delta_features": 28,
            "mechanism_dimensions": 6,
            "extreme_tail_threshold": 2.0,
            "extreme_tail_weight_in_blend": 0.30,
            "residual_boost_weight_in_blend": 0.50,
            "interaction_tensor_weight_in_blend": 0.10,
            "contrastive_embedding_weight_in_blend": 0.10,
            "optimal_tensor_rank": 8,
            "correction_cap": 0.15,
            "meta_uncertainty_calibrator": "Monotonic Positive Ridge (alpha=100.0)",
            "ood_filtering": "Zero-variance Dev features excluded from PCA",
            "random_seed": 42
        },
        "cryptographic_hashes": file_hashes
    }
    
    out_file = "results/stage76/STAGE76_FROZEN_CONFIG.json"
    with open(out_file, "w") as f:
        json.dump(frozen_config, f, indent=2)
        
    print(f"\n  Cryptographic freeze complete. Saved {out_file}")

if __name__ == "__main__":
    main()

"""
Stage 40 — Step 05: Build Target-Free Reliability & Gating Modes
================================================================
Fits kNN feature support density strictly on training mutations (target-free).
Computes composite reliability R(X) and evaluates the 5 gating modes:
A. None
B. Linear
C. Sqrt
D. Threshold
E. Soft floor
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40.reliability_gate import TargetFreeReliabilityModel, ReliabilityGate


def train_reliability_and_gates():
    print("=" * 70)
    print("STAGE 40 — STEP 05: BUILD TARGET-FREE RELIABILITY & GATES")
    print("=" * 70)

    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    X_train = res_data['X_train']
    X_bench = res_data['X_bench']
    folds = res_data['folds']
    mutation_ids_oof = res_data['mutation_ids_oof']

    sign_data = np.load(ROOT / "results/stage40/stage40_sign_probs.npz", allow_pickle=True)
    p_pos_oof = sign_data['p_pos_oof']
    p_pos_bench = sign_data['p_pos_bench']

    n_samples = len(X_train)
    rel_oof = np.zeros(n_samples, dtype=np.float64)
    feat_support_oof = np.zeros(n_samples, dtype=np.float64)

    rel_bench_list = []
    feat_support_bench_list = []

    unique_folds = np.sort(np.unique(folds))
    for f in unique_folds:
        tr_idx = (folds != f)
        val_idx = (folds == f)

        model = TargetFreeReliabilityModel(k_neighbors=15)
        model.fit(X_train[tr_idx])

        # Evaluate on validation split
        feat_support_oof[val_idx] = model.compute_feature_support(X_train[val_idx])
        rel_oof[val_idx] = model.compute_reliability(p_pos_oof[val_idx], X_train[val_idx])

        # Evaluate on benchmark
        feat_support_bench_list.append(model.compute_feature_support(X_bench))
        rel_bench_list.append(model.compute_reliability(p_pos_bench, X_bench))

    feat_support_bench = np.mean(feat_support_bench_list, axis=0)
    rel_bench = np.mean(rel_bench_list, axis=0)

    print(f"  OOF Feature Support: Mean={np.mean(feat_support_oof):.4f}, Std={np.std(feat_support_oof):.4f}")
    print(f"  OOF Reliability:     Mean={np.mean(rel_oof):.4f}, Median={np.median(rel_oof):.4f}")
    print(f"  Bench Feature Support: Mean={np.mean(feat_support_bench):.4f}, Std={np.std(feat_support_bench):.4f}")
    print(f"  Bench Reliability:     Mean={np.mean(rel_bench):.4f}, Median={np.median(rel_bench):.4f}")

    # Compute gate multipliers for all 5 modes
    gate_modes = ['none', 'linear', 'sqrt', 'threshold', 'soft_floor']
    gates_oof = {}
    gates_bench = {}

    for mode in gate_modes:
        gate = ReliabilityGate(mode=mode, tau=0.05, rho=0.05)
        gates_oof[mode] = gate.compute_gate(rel_oof)
        gates_bench[mode] = gate.compute_gate(rel_bench)
        print(f"  Gate [{mode:12s}] OOF Mean={np.mean(gates_oof[mode]):.4f}, Bench Mean={np.mean(gates_bench[mode]):.4f}")

    df_rel = pd.DataFrame({
        'mutation_id': mutation_ids_oof,
        'feature_support': feat_support_oof,
        'reliability': rel_oof,
    })
    for mode in gate_modes:
        df_rel[f'gate_{mode}'] = gates_oof[mode]

    out_csv = ROOT / "results/stage40/stage40_reliability.csv"
    df_rel.to_csv(out_csv, index=False)

    out_npz = ROOT / "results/stage40/stage40_reliability.npz"
    np.savez_compressed(
        out_npz,
        rel_oof=rel_oof,
        feat_support_oof=feat_support_oof,
        rel_bench=rel_bench,
        feat_support_bench=feat_support_bench,
        gates_oof=gates_oof,
        gates_bench=gates_bench,
    )
    print(f"\n  Saved: {out_csv}")
    print(f"  Saved: {out_npz}\n" + "=" * 70)
    return {
        'rel_oof': rel_oof,
        'rel_bench': rel_bench,
        'gates_oof': gates_oof,
        'gates_bench': gates_bench,
    }


if __name__ == "__main__":
    train_reliability_and_gates()

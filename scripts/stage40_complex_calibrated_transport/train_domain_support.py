"""
Stage 40 — Step 06: Train Complex-Aware Domain Support Model
============================================================
Fits domain support model D(X) strictly on training fold complexes (target-free).
Evaluates domain support modifier D(X) in [0, 1] on held-out validation folds and
zero-shot benchmark mutations.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40.domain_support import DomainSupportModel


def train_domain_support_models():
    print("=" * 70)
    print("STAGE 40 — STEP 06: TRAIN COMPLEX-AWARE DOMAIN SUPPORT")
    print("=" * 70)

    res_data = np.load(ROOT / "results/stage40/stage40_oof_residuals.npz", allow_pickle=True)
    X_train = res_data['X_train']
    X_bench = res_data['X_bench']
    folds = res_data['folds']
    complex_ids_oof = res_data['complex_ids_oof']
    mutation_ids_oof = res_data['mutation_ids_oof']

    n_samples = len(X_train)
    D_oof = np.zeros(n_samples, dtype=np.float64)
    D_bench_list = []

    unique_folds = np.sort(np.unique(folds))
    for f in unique_folds:
        tr_idx = (folds != f)
        val_idx = (folds == f)

        dsm = DomainSupportModel(n_complex_neighbors=5)
        dsm.fit(X_train[tr_idx], complex_ids_oof[tr_idx])

        D_oof[val_idx] = dsm.compute_domain_support(X_train[val_idx])
        D_bench_list.append(dsm.compute_domain_support(X_bench))

    D_bench = np.mean(D_bench_list, axis=0)

    print(f"  OOF Domain Support D(X):   Mean={np.mean(D_oof):.4f}, Median={np.median(D_oof):.4f}, Std={np.std(D_oof):.4f}")
    print(f"  Bench Domain Support D(X): Mean={np.mean(D_bench):.4f}, Median={np.median(D_bench):.4f}, Std={np.std(D_bench):.4f}")

    df_dom = pd.DataFrame({
        'mutation_id': mutation_ids_oof,
        'complex_id': complex_ids_oof,
        'domain_support_oof': D_oof,
    })
    out_csv = ROOT / "results/stage40/stage40_domain_support.csv"
    df_dom.to_csv(out_csv, index=False)

    out_npz = ROOT / "results/stage40/stage40_domain_support.npz"
    np.savez_compressed(
        out_npz,
        D_oof=D_oof,
        D_bench=D_bench,
    )
    print(f"\n  Saved: {out_csv}")
    print(f"  Saved: {out_npz}\n" + "=" * 70)
    return {
        'D_oof': D_oof,
        'D_bench': D_bench,
    }


if __name__ == "__main__":
    train_domain_support_models()

"""
Stage 40 Leakage & Zero-Shot Isolation Tests
============================================
Audits data boundaries and guarantees strict zero-shot isolation.
"""

import sys
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def test_zero_shot_boundary_isolation():
    # Load training mutations from stage36 OOF artifact
    oof_data = np.load(ROOT / "data/stage36/stage36_oof_residuals.npz", allow_pickle=True)
    tr_muts = set(oof_data['mutation_ids'])
    tr_complexes = set(oof_data['complex_ids'])

    # Benchmark mutations
    bench_preds = pd.read_csv(ROOT / "results/stage36/STAGE36_PREDICTIONS.csv")
    bm_complexes = set(bench_preds['complex_id'].dropna())
    bm_muts = set(bench_preds['mutation_id'].dropna())

    # Check isolation
    overlap_muts = tr_muts.intersection(bm_muts)
    assert len(overlap_muts) == 0, f"Leakage detected: {len(overlap_muts)} overlapping mutations!"

    overlap_complexes = tr_complexes.intersection(bm_complexes)
    assert len(overlap_complexes) == 0, f"Complex leakage: {len(overlap_complexes)} overlapping complexes!"
    assert len(bm_complexes) == 93, f"Expected 93 unseen complexes, got {len(bm_complexes)}"


def test_nested_group_kfold_isolation():
    oof_data = np.load(ROOT / "data/stage36/stage36_oof_residuals.npz", allow_pickle=True)
    complexes = oof_data['complex_ids']
    folds = oof_data['folds']

    # Verify that each complex in the official dataset belongs to exactly one fold
    df_folds = pd.DataFrame({'complex_id': complexes, 'fold': folds}).drop_duplicates()
    complex_fold_counts = df_folds.groupby('complex_id')['fold'].nunique()
    assert (complex_fold_counts == 1).all(), "Complex leakage across folds in official OOF data!"

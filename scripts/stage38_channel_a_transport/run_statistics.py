"""
Stage 38 — Step 14: Run Bootstrap and Permutation Statistics
============================================================
Runs 2000 paired bootstrap iterations and 10000 permutations.
"""

import sys
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import step14_statistics


def main():
    preds = pd.read_csv(ROOT / 'results/stage38/STAGE38_PREDICTIONS.csv')
    bm_results = {
        'y_true_bm': preds['y_true'].values,
        'y36_bm': preds['y_stage36'].values,
        'y38_bm': preds['y_stage38'].values,
    }
    boot_res, perm_res = step14_statistics(bm_results)
    print("Statistical tests completed successfully.")


if __name__ == '__main__':
    main()

"""
Stage 39 — Step 12: Run Statistics
==================================
Runs 2,000 paired bootstrap replicates and 10,000 paired permutation tests.
"""

import sys
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import step12_13_diagnostics


def main():
    preds = pd.read_csv(ROOT / 'results/stage39/STAGE39_PREDICTIONS.csv')
    bm_results = {
        'y_true_bm': preds['y_true'].values,
        'y36_bm': preds['y_stage36'].values,
        'y39_bm': preds['y_stage39'].values,
        'complex_ids_bm': preds['complex_id'].values,
    }
    boot_res, perm_res, _, _, _, _ = step12_13_diagnostics(bm_results)
    print("Statistical significance testing completed successfully.")


if __name__ == '__main__':
    main()

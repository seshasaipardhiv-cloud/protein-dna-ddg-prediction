"""
Stage 38: Leakage and Information Flow Audit
============================================
Verifies no data leakage from benchmark labels occurred during model selection.
"""

import sys
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step01_reproduce_stage36, step02_rebuild_oof_residuals, leakage_audit
)


def main():
    bench_preds_raw, y_true_bm, y35_bm, y36_bm = step01_reproduce_stage36()
    train_data = step02_rebuild_oof_residuals()
    config_path = ROOT / 'results/stage38/STAGE38_FROZEN_CONFIG.json'
    config = json.load(open(config_path)) if config_path.exists() else {}
    bench_data = {'y_true_bm': y_true_bm, 'y35_bm': y35_bm, 'y36_bm': y36_bm}
    audit = leakage_audit(bench_data, train_data, config)
    print("Leakage audit completed successfully.")


if __name__ == '__main__':
    main()

"""
Stage 38 — Step 03: Train Channel A
===================================
Trains XGBoost Channel A model over 5 folds and 5 seeds.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step02_rebuild_oof_residuals, step03_train_channel_a
)


def main():
    train_data = step02_rebuild_oof_residuals()
    oof_preds, bench_preds_dict, feature_importances = step03_train_channel_a(train_data)
    print("Channel A training completed successfully.")


if __name__ == '__main__':
    main()

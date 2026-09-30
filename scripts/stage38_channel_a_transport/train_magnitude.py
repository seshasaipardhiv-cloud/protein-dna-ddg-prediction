"""
Stage 38 — Step 06: Train Magnitude Model
=========================================
Trains regression models for |r35| magnitude prediction.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step02_rebuild_oof_residuals, step03_train_channel_a, step06_magnitude_model
)


def main():
    train_data = step02_rebuild_oof_residuals()
    oof_preds, _, _ = step03_train_channel_a(train_data)
    mag_results = step06_magnitude_model(train_data, oof_preds)
    print("Magnitude model training completed successfully.")


if __name__ == '__main__':
    main()

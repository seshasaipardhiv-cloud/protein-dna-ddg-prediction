"""
Stage 38 — Step 08: Run Placebo Controls
========================================
Runs full shuffle, sign shuffle, magnitude shuffle, and Gaussian noise controls.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step02_rebuild_oof_residuals, step03_train_channel_a, step04_wide_alpha,
    step08_placebos
)


def main():
    train_data = step02_rebuild_oof_residuals()
    oof_preds, _, _ = step03_train_channel_a(train_data)
    alpha_res = step04_wide_alpha(train_data, oof_preds)
    controls = step08_placebos(train_data, oof_preds, alpha_res['production_alpha'])
    print("Placebo controls completed successfully.")


if __name__ == '__main__':
    main()

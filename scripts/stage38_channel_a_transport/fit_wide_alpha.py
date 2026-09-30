"""
Stage 38 — Step 04: Fit Wide Alpha
==================================
Performs unconstrained and wide-bounded nested calibration for alpha_A.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step02_rebuild_oof_residuals, step03_train_channel_a, step04_wide_alpha
)


def main():
    train_data = step02_rebuild_oof_residuals()
    oof_preds, _, _ = step03_train_channel_a(train_data)
    alpha_result = step04_wide_alpha(train_data, oof_preds)
    print("Wide-alpha fitting completed successfully.")


if __name__ == '__main__':
    main()

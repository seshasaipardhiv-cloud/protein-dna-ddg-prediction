"""
Stage 38 — Step 07b: Run Rank and Information Controls
======================================================
Evaluates rank-only, sign-only, and magnitude-only decompositions.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step02_rebuild_oof_residuals, step03_train_channel_a, step04_wide_alpha,
    step05_direction_model, step06_magnitude_model, step07_rank_controls
)


def main():
    train_data = step02_rebuild_oof_residuals()
    oof_preds, _, _ = step03_train_channel_a(train_data)
    alpha_res = step04_wide_alpha(train_data, oof_preds)
    dir_res = step05_direction_model(train_data, oof_preds)
    mag_res = step06_magnitude_model(train_data, oof_preds)
    decomp, _ = step07_rank_controls(
        train_data, oof_preds, alpha_res['production_alpha'], dir_res, mag_res
    )
    print("Rank and decomposition controls completed successfully.")


if __name__ == '__main__':
    main()

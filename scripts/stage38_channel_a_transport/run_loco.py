"""
Stage 38 — Step 11: Run Leave-One-Complex-Out (LOCO)
====================================================
Evaluates generalization across unseen PDB complexes.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step02_rebuild_oof_residuals, step03_train_channel_a, step04_wide_alpha,
    step11_loco
)


def main():
    train_data = step02_rebuild_oof_residuals()
    oof_preds, _, _ = step03_train_channel_a(train_data)
    alpha_res = step04_wide_alpha(train_data, oof_preds)
    df_loco, weighted_dr2 = step11_loco(train_data, oof_preds, alpha_res['production_alpha'])
    print("LOCO evaluation completed successfully.")


if __name__ == '__main__':
    main()

"""
Stage 39 — Step 03a: Train Direction Models
===========================================
Trains probabilistic direction classifiers P(r36 > 0 | X).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step03_train_direction
)


def main():
    data = step02_build_oof_residuals()
    dir_results, p_pos_oof, p_pos_bench = step03_train_direction(data)
    print("Direction model training completed successfully.")


if __name__ == '__main__':
    main()

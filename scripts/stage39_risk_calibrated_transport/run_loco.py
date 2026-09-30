"""
Stage 39 — Step 09: Run Leave-One-Complex-Out (LOCO)
====================================================
Evaluates risk-calibrated residual transport across unseen complexes in LOCO.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step03_train_direction, step04_train_magnitude,
    step05_build_reliability, step09_loco, TrainingDerivedCap
)


def main():
    data = step02_build_oof_residuals()
    dir_results, p_pos_oof, p_pos_bench = step03_train_direction(data)
    mag_results, mag_oof, mag_bench = step04_train_magnitude(data)
    _, rel_oof, _, _, _ = step05_build_reliability(data, p_pos_oof, p_pos_bench)
    cap = TrainingDerivedCap(percentile=95.0).fit(data['r36_oof'])
    df_loco, loco_dr2 = step09_loco(data, dir_results, mag_results, rel_oof, cap)
    print("LOCO evaluation completed successfully.")


if __name__ == '__main__':
    main()

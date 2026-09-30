"""
Stage 39 — Step 07: Run Placebos and Negative Controls
======================================================
Runs random sign, random magnitude, shuffled score, random reliability,
and shuffled residual labels controls.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step03_train_direction, step04_train_magnitude,
    step05_build_reliability, step06_07_controls, TrainingDerivedCap
)


def main():
    data = step02_build_oof_residuals()
    _, p_pos_oof, p_pos_bench = step03_train_direction(data)
    _, mag_oof, mag_bench = step04_train_magnitude(data)
    _, rel_oof, rel_bench, _, _ = step05_build_reliability(data, p_pos_oof, p_pos_bench)
    cap = TrainingDerivedCap(percentile=95.0).fit(data['r36_oof'])
    _, df_placebos, _ = step06_07_controls(data, p_pos_oof, mag_oof, rel_oof, cap.cap_value)
    print("Placebo controls evaluation completed successfully.")


if __name__ == '__main__':
    main()

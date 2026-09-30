"""
Stage 39 — Step 05: Build Reliability Model
===========================================
Constructs target-free composite reliability scores R(X) in [0, 1].
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step02_build_oof_residuals, step03_train_direction, step05_build_reliability
)


def main():
    data = step02_build_oof_residuals()
    _, p_pos_oof, p_pos_bench = step03_train_direction(data)
    rel_model, rel_oof, rel_bench, _, _ = step05_build_reliability(data, p_pos_oof, p_pos_bench)
    print("Reliability modeling completed successfully.")


if __name__ == '__main__':
    main()

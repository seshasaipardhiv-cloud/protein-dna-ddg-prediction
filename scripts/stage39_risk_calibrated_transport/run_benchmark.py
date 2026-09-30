"""
Stage 39 — Step 11: Run Benchmark Evaluation
============================================
Evaluates untouched 976 benchmark with frozen configuration.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage39_risk_calibrated_transport.run_stage39_pipeline import (
    step01_reproduce_stage36, step02_build_oof_residuals, step03_train_direction,
    step04_train_magnitude, step05_build_reliability, step10_freeze_config,
    step11_benchmark_evaluation, TrainingDerivedCap
)


def main():
    bench_preds_raw, y_true_bm, y35_bm, y36_bm = step01_reproduce_stage36()
    data = step02_build_oof_residuals()
    dir_results, p_pos_oof, p_pos_bench = step03_train_direction(data)
    mag_results, mag_oof, mag_bench = step04_train_magnitude(data)
    rel_model, rel_oof, rel_bench, _, _ = step05_build_reliability(data, p_pos_oof, p_pos_bench)
    cap = TrainingDerivedCap(percentile=95.0).fit(data['r36_oof'])
    config = step10_freeze_config(dir_results, mag_results, rel_model, cap)
    bm_res = step11_benchmark_evaluation(data, p_pos_bench, mag_bench, rel_bench, cap, bench_preds_raw)
    print("Benchmark evaluation completed successfully.")


if __name__ == '__main__':
    main()

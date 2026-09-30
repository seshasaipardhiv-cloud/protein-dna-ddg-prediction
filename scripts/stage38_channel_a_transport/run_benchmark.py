"""
Stage 38 — Step 13: Run Benchmark Evaluation
============================================
Evaluates untouched 976 benchmark with frozen configuration.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage38_channel_a_transport.run_stage38_pipeline import (
    step01_reproduce_stage36, step02_rebuild_oof_residuals, step03_train_channel_a,
    step04_wide_alpha, step12_freeze_config, step13_benchmark_evaluation
)


def main():
    bench_preds_raw, y_true_bm, y35_bm, y36_bm = step01_reproduce_stage36()
    train_data = step02_rebuild_oof_residuals()
    oof_preds, bench_preds_dict, feature_importances = step03_train_channel_a(train_data)
    alpha_res = step04_wide_alpha(train_data, oof_preds)
    final_alpha, config = step12_freeze_config(
        alpha_res, alpha_res['shrink_result'], feature_importances
    )
    bench_data = {'y_true_bm': y_true_bm, 'y35_bm': y35_bm, 'y36_bm': y36_bm}
    bm_res = step13_benchmark_evaluation(bench_data, bench_preds_dict, final_alpha, config)
    print("Benchmark evaluation completed successfully.")


if __name__ == '__main__':
    main()

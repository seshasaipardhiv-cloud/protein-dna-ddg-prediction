"""
Stage 52 - Master Pipeline Runner
OOF Residual Signal Census + Orthogonal Multi-Expert Stack

Executes all 24 steps of the Stage 52 pipeline in strict sequence:
  01 - Freeze governance & benchmark sealing
  02 - Align all experts & residual signal inventory
  03 - Audit candidate expert leakage
  04 - Build strict out-of-fold expert predictions
  05 - Residual signal census & pairwise value diagnostic
  06 - Pairwise residual correlation matrix
  07 - Orthogonal residual signal analysis
  08 - Expert clustering & multicollinearity control
  09 - Nested ridge residual stack
  10 - Nested elastic net residual stack
  11 - Nested NNLS & signed constrained stacking
  12 - Forward residual selection & multi-stage expert search
  13 - Error-covariance optimal stacking
  14 - Uncertainty-aware expert gating
  15 - Mutation-type conditional stack
  16 - Pseudo-blind development validation
  17 - Negative controls (7 null hypotheses)
  18 - Candidate model competition & selection
  19 - Freeze configuration & pre-register model (hashes config, sets BENCHMARK_FROZEN=true)
  20 - Final frozen benchmark evaluation (gated, opens benchmark only after step 19)
  21 - Rigorous statistical significance audit
  22 - Formal leakage audit & verification
  23 - End-to-end reproducibility verification
  24 - Generate executive report & scoreboard outputs
"""

import sys
import time
import importlib.util
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage52_oof_residual_signal_stack"


STEPS = [
    ("Step 01: Freeze Governance", SCRIPTS_DIR / "01_freeze_governance.py"),
    ("Step 02: Align All Experts", SCRIPTS_DIR / "02_align_all_experts.py"),
    ("Step 03: Audit Expert Leakage", SCRIPTS_DIR / "03_audit_expert_leakage.py"),
    ("Step 04: Build Strict OOF Experts", SCRIPTS_DIR / "04_build_strict_oof_experts.py"),
    ("Step 05: Residual Signal Census", SCRIPTS_DIR / "05_residual_signal_census.py"),
    ("Step 06: Residual Correlation Matrix", SCRIPTS_DIR / "06_residual_correlation.py"),
    ("Step 07: Orthogonal Signal Analysis", SCRIPTS_DIR / "07_orthogonal_signal.py"),
    ("Step 08: Expert Clustering", SCRIPTS_DIR / "08_expert_clustering.py"),
    ("Step 09: Nested Ridge Stack", SCRIPTS_DIR / "09_nested_ridge_stack.py"),
    ("Step 10: Nested Elastic Net", SCRIPTS_DIR / "10_nested_elastic_net.py"),
    ("Step 11: Nested NNLS & Constrained", SCRIPTS_DIR / "11_nested_nnls.py"),
    ("Step 12: Forward Residual Selection", SCRIPTS_DIR / "12_forward_residual_selection.py"),
    ("Step 13: Covariance Stack", SCRIPTS_DIR / "13_covariance_stack.py"),
    ("Step 14: Uncertainty Gate", SCRIPTS_DIR / "14_uncertainty_gate.py"),
    ("Step 15: Mutation Conditional Stack", SCRIPTS_DIR / "15_mutation_conditional_stack.py"),
    ("Step 16: Pseudo-Blind Validation", SCRIPTS_DIR / "16_pseudoblind_validation.py"),
    ("Step 17: Negative Controls", SCRIPTS_DIR / "17_negative_controls.py"),
    ("Step 18: Candidate Competition", SCRIPTS_DIR / "18_candidate_competition.py"),
    ("Step 19: Freeze Configuration", SCRIPTS_DIR / "19_freeze_config.py"),
    ("Step 20: Final Benchmark Evaluation", SCRIPTS_DIR / "20_final_benchmark.py"),
    ("Step 21: Statistical Significance Audit", SCRIPTS_DIR / "21_statistics.py"),
    ("Step 22: Leakage Audit", SCRIPTS_DIR / "22_leakage_audit.py"),
    ("Step 23: Reproducibility Verification", SCRIPTS_DIR / "23_reproducibility.py"),
    ("Step 24: Generate Executive Report", SCRIPTS_DIR / "24_generate_report.py"),
]


def run_pipeline():
    start_total = time.time()
    print("=" * 80)
    print("STAGE 52: OOF RESIDUAL SIGNAL CENSUS + ORTHOGONAL MULTI-EXPERT STACK")
    print("STARTING FULL END-TO-END AUTOMATED PIPELINE EXECUTION")
    print("=" * 80)

    for i, (name, path) in enumerate(STEPS, start=1):
        step_start = time.time()
        print(f"\n[{i:02d}/{len(STEPS):02d}] EXECUTING: {name}")
        print("-" * 80)

        if not path.exists():
            print(f"FATAL ERROR: Script not found: {path}")
            sys.exit(1)

        spec = importlib.util.spec_from_file_location(f"step_{i:02d}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Call the run_* function
        main_fns = [k for k in dir(mod) if k.startswith("run_")]
        if main_fns:
            fn = getattr(mod, main_fns[0])
            fn()
        else:
            print(f"Warning: No run_* function found in {path.name}")

        dur = time.time() - step_start
        print(f"[{i:02d}/{len(STEPS):02d}] COMPLETED: {name} in {dur:.2f}s")

    total_dur = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 52 PIPELINE FULLY COMPLETED in {total_dur:.2f}s ({total_dur/60:.2f} minutes)")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline()

"""
Stage 57 — Master Pipeline Runner.
Orchestrates steps 01 through 29 of the Counterfactual Mutation Vector Field pipeline:
  01. Freeze Governance & Baseline Assertion
  02. Align Stage 56 OOF Predictions & Residuals
  03. Build Continuous Transformation Coordinates
  04. Build Transformation Vectors (Direction & Magnitude)
  05. Build Cross-Complex Transformation Neighbours
  06. Fit Local Jacobian Models
  07. Path-Integrated Residual Transport
  08. Estimate Path Curvature & Directional Consistency
  09. Estimate Vector-Field Curl & Integrability
  10. Build Chemistry Vector Field (VF-A)
  11. Build Structural Vector Field (VF-B)
  12. Build Latent Vector Field (VF-C)
  13. Vector Field Consensus Ensemble
  14. Orthogonalize against Stage 56 Signals
  15. Decision-Theoretic Safety Gate & Action Grid
  16. Active Fraction Selection via Nested CV
  17. Nested Candidate Competition
  18. Pseudo-Blind Validation (300 splits)
  19. Vector-Field Placebos & Negative Controls
  20. Matched Random-Policy Oracle
  21. Vector Sign Reversal Test
  22. Curvature Stress Test
  23. Freeze Configuration & Benchmark Seal
  24. Final Benchmark Evaluation (Single Execution)
  25. Statistical Significance Testing
  26. Complex-Level & Correction Amplitude Audit
  27. Leakage & Isolation Audit
  28. Reproducibility Audit
  29. Generate Final Scientific Report
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    "01_freeze_governance.py",
    "02_align_stage56_oof.py",
    "03_build_transformation_coordinates.py",
    "04_build_mutation_vectors.py",
    "05_build_cross_complex_neighbours.py",
    "06_fit_local_jacobian.py",
    "07_build_path_integrals.py",
    "08_estimate_path_curvature.py",
    "09_estimate_vector_curl.py",
    "10_build_chemistry_field.py",
    "11_build_structure_field.py",
    "12_build_latent_field.py",
    "13_vector_field_consensus.py",
    "14_orthogonalize_against_stage56.py",
    "15_decision_theoretic_gate.py",
    "16_active_fraction_selection.py",
    "17_nested_candidate_competition.py",
    "18_pseudoblind_validation.py",
    "19_vector_placebos.py",
    "20_random_oracle.py",
    "21_vector_reversal_test.py",
    "22_curvature_stress_test.py",
    "23_freeze_config.py",
    "24_final_benchmark.py",
    "25_statistics.py",
    "26_complex_level_analysis.py",
    "27_leakage_audit.py",
    "28_reproducibility.py",
    "29_generate_report.py"
]

def run_pipeline():
    script_dir = Path("scripts/stage57_counterfactual_vector_field")
    t0 = time.time()
    print("=" * 80)
    print("STAGE 57 PIPELINE EXECUTION START")
    print("=" * 80)
    
    for idx, sname in enumerate(SCRIPTS, 1):
        spath = script_dir / sname
        assert spath.exists(), f"Missing script: {spath}"
        
        print(f"\n[{idx:02d}/{len(SCRIPTS):02d}] Executing: {sname}...")
        t_start = time.time()
        res = subprocess.run([sys.executable, str(spath)], capture_output=True, text=True)
        t_elapsed = time.time() - t_start
        
        if res.returncode != 0:
            print(f"FAILED: {sname} (exit code {res.returncode})")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(res.returncode)
        else:
            print(f"DONE in {t_elapsed:.2f}s")
            # Print last few lines of stdout
            lines = res.stdout.strip().split("\n")
            for l in lines[-3:]:
                print("   ", l)
                
    total_time = time.time() - t0
    print("\n" + "=" * 80)
    print(f"STAGE 57 PIPELINE COMPLETED SUCCESSFULLY in {total_time/60:.2f} minutes.")
    print("=" * 80)

if __name__ == "__main__":
    run_pipeline()

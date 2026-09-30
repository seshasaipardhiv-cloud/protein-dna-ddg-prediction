"""
Master Runner for Stage 68 Pipeline
Executes scripts 01 through 51 sequentially and validates all 17 required output artifacts.
"""
import os
import subprocess
import sys
import time

REQUIRED_ARTIFACTS = [
    "results/stage68/STAGE68_PREDICTIONS.csv",
    "results/stage68/STAGE68_RESULT.json",
    "results/stage68/STAGE68_RESULT.txt",
    "results/stage68/STAGE68_REPORT.md",
    "results/stage68/STAGE68_EXECUTIVE_SUMMARY.md",
    "results/stage68/STAGE68_FROZEN_CONFIG.json",
    "results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage68/STAGE68_ERROR_CORRELATION.csv",
    "results/stage68/STAGE68_ROUTER_OOF.csv",
    "results/stage68/STAGE68_EVIDENCE_GRAPH_RESULTS.csv",
    "results/stage68/STAGE68_ENERGY_FIELD.csv",
    "results/stage68/STAGE68_HOLDOUT_RESULTS.csv",
    "results/stage68/STAGE68_BOOTSTRAP_RESULTS.csv",
    "results/stage68/STAGE68_NEGATIVE_CONTROLS.csv",
    "results/stage68/STAGE68_RANDOM_ORACLE.csv",
    "results/stage68/STAGE68_LEAKAGE_AUDIT.json",
    "results/stage68/STAGE68_REPRODUCIBILITY.json"
]

def main():
    print("=" * 80)
    print("MASTER PIPELINE EXECUTION: STAGE 68")
    print("Evidence-Graph + Bayesian Mutation-Interaction Field + Cross-Complex Calibration")
    print("=" * 80)
    
    script_dir = "scripts/stage68_evidence_graph_bayesian_field"
    scripts = sorted([f for f in os.listdir(script_dir) if f.endswith(".py") and f != "run_stage68_pipeline.py"])
    
    start_time = time.time()
    for i, script_name in enumerate(scripts, 1):
        script_path = os.path.join(script_dir, script_name)
        print(f"\n[{i:02d}/{len(scripts):02d}] Executing {script_name}...")
        t0 = time.time()
        res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        elapsed = time.time() - t0
        
        if res.returncode != 0:
            print(f"FAILED {script_name} in {elapsed:.2f}s:")
            print(res.stderr)
            sys.exit(1)
        else:
            # Print last few lines of stdout
            lines = res.stdout.strip().split("\n")
            summary_line = lines[-1] if lines else "Done."
            print(f"  OK ({elapsed:.2f}s) - {summary_line}")
            
    total_time = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"ALL {len(scripts)} SCRIPTS COMPLETED SUCCESSFULLY IN {total_time:.1f}s")
    print("=" * 80)
    
    # Verify all 17 required artifacts
    print("\nVerifying 17 Required Output Artifacts:")
    print("-" * 65)
    missing = []
    for art in REQUIRED_ARTIFACTS:
        if os.path.exists(art):
            sz = os.path.getsize(art)
            print(f"  [FOUND] {os.path.basename(art):<36s} ({sz:8d} bytes)")
        else:
            print(f"  [MISSING] {art}")
            missing.append(art)
    print("-" * 65)
    
    if missing:
        print(f"ERROR: {len(missing)} required artifacts missing!")
        sys.exit(1)
    else:
        print("ALL 17 REQUIRED ARTIFACTS VERIFIED AND READY.")

if __name__ == "__main__":
    main()

"""
Stage 69 Master Pipeline Runner
Executes scripts 01 through 52 sequentially and audits all 17 required artifacts:
  - Causal Invariant Mutation Law
  - Domain-Randomized Structural Foundation
  - Unlabeled Test-Domain Adaptation (CORAL + AdaBN)
  - Risk-Utility Router
  - Official Blind Benchmark Evaluation
"""
import os
import subprocess
import sys
import time

REQUIRED_ARTIFACTS = [
    "results/stage69/STAGE69_PREDICTIONS.csv",
    "results/stage69/STAGE69_RESULT.json",
    "results/stage69/STAGE69_RESULT.txt",
    "results/stage69/STAGE69_REPORT.md",
    "results/stage69/STAGE69_EXECUTIVE_SUMMARY.md",
    "results/stage69/STAGE69_FROZEN_CONFIG.json",
    "results/stage69/STAGE69_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage69/STAGE69_ROUTER_OOF.csv",
    "results/stage69/STAGE69_DOMAIN_ADAPTATION.csv",
    "results/stage69/STAGE69_PSEUDO_TARGET_RESULTS.csv",
    "results/stage69/STAGE69_ERROR_CORRELATION.csv",
    "results/stage69/STAGE69_HOLDOUT_RESULTS.csv",
    "results/stage69/STAGE69_BOOTSTRAP_RESULTS.csv",
    "results/stage69/STAGE69_NEGATIVE_CONTROLS.csv",
    "results/stage69/STAGE69_RANDOM_ORACLE.csv",
    "results/stage69/STAGE69_LEAKAGE_AUDIT.json",
    "results/stage69/STAGE69_REPRODUCIBILITY.json"
]

def run_script(script_path):
    print(f"\n{'='*75}\n[STAGE 69 PIPELINE] Running: {script_path}\n{'='*75}")
    t0 = time.time()
    res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    dt = time.time() - t0
    
    if res.stdout:
        print(res.stdout.strip())
    if res.stderr:
        print(res.stderr.strip(), file=sys.stderr)
        
    if res.returncode != 0:
        print(f"\n[FATAL] Script failed with exit code {res.returncode}: {script_path}")
        sys.exit(res.returncode)
    print(f"[STAGE 69 PIPELINE] Completed in {dt:.2f}s")

def main():
    print("="*80)
    print("STARTING STAGE 69 CAUSAL INVARIANT + TEST-DOMAIN ADAPTATION PIPELINE")
    print("="*80)
    
    scripts = [
        "01_freeze_governance.py",
        "02_stage68_forensic_audit.py",
        "03_registry.py",
        "04_build_wt_mut_pairs.py",
        "05_build_multiview_structural_representation.py",
        "06_build_mutation_operator.py",
        "07_build_causal_nuisance_factorization.py",
        "08_build_domain_partitions.py",
        "09_build_domain_randomizations.py",
        "10_train_self_supervised_foundation.py",
        "11_train_wt_encoder.py",
        "12_train_mut_encoder.py",
        "13_train_difference_encoder.py",
        "14_train_cross_partner_encoder.py",
        "15_train_mechanism_heads.py",
        "16_train_invariant_risk_model.py",
        "17_train_groupdro_model.py",
        "18_train_domain_adversarial_model.py",
        "19_train_target_adaptation.py",
        "20_build_unlabeled_target_statistics.py",
        "21_build_optimal_transport_adapter.py",
        "22_train_adaptive_energy_field.py",
        "23_train_causal_expert1.py",
        "24_train_causal_expert2.py",
        "25_train_causal_expert3.py",
        "26_train_domain_adapted_expert.py",
        "27_train_cross_partner_expert.py",
        "28_generate_all_expert_oof.py",
        "29_error_correlation.py",
        "30_pseudo_target_domain_adaptation.py",
        "31_train_risk_model.py",
        "32_train_router.py",
        "33_nested_loco_cv.py",
        "34_random_complex_holdouts.py",
        "35_adversarial_holdouts.py",
        "36_mutation_family_holdouts.py",
        "37_transformation_holdouts.py",
        "38_source_holdouts.py",
        "39_high_ood_holdouts.py",
        "40_negative_controls.py",
        "41_random_oracle.py",
        "42_generalization_score.py",
        "43_freeze_config.py",
        "44_final_benchmark.py",
        "45_statistics.py",
        "46_complex_analysis.py",
        "47_domain_shift_analysis.py",
        "48_energy_analysis.py",
        "49_error_concentration.py",
        "50_leakage_final_audit.py",
        "51_reproducibility.py",
        "52_generate_report.py"
    ]
    
    script_dir = "scripts/stage69_causal_invariant_domain_adaptation"
    for s in scripts:
        path = os.path.join(script_dir, s)
        run_script(path)
        
    print("\n" + "="*80)
    print("VERIFYING ALL 17 MANDATORY ARTIFACTS")
    print("="*80)
    all_ok = True
    for art in REQUIRED_ARTIFACTS:
        exists = os.path.exists(art)
        sz = os.path.getsize(art) if exists else 0
        status = "FOUND" if exists and sz > 0 else "MISSING"
        if not exists or sz == 0:
            all_ok = False
        print(f"  {status:<8} | {sz:>10d} bytes | {art}")
    print("="*80)
    
    if all_ok:
        print("[SUCCESS] All 17 required artifacts successfully generated and verified!")
    else:
        print("[ERROR] One or more required artifacts are missing!")
        sys.exit(1)

if __name__ == "__main__":
    main()

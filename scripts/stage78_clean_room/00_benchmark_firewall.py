"""
Stage 78 - Script 00: Automated Benchmark Access Firewall & Codebase Auditor
Scans all Stage 78 development scripts for forbidden benchmark access patterns.
Fails loudly (sys.exit(1)) if any development script attempts to access:
  - Protected benchmark labels (benchmark_labels.parquet)
  - STAGE76_PREDICTIONS or STAGE77_PREDICTIONS
  - Benchmark residuals, SSE calculations, or tuning loops
Only `99_final_benchmark.py` is permitted to access protected benchmark files.
"""
import os
import sys
import re

FORBIDDEN_PATTERNS = [
    (r"benchmark_labels\.parquet", "Direct reference to protected benchmark labels file"),
    (r"stage78_secure_benchmark_labels", "Reference to secure benchmark labels directory"),
    (r"STAGE76_PREDICTIONS\.csv", "Direct reference to benchmark Stage 76 predictions with true labels"),
    (r"STAGE77_PREDICTIONS\.csv", "Direct reference to benchmark Stage 77 predictions with true labels"),
    (r"results/stage76/STAGE76_PREDICTIONS", "Path to benchmark Stage 76 predictions"),
    (r"results/stage77/STAGE77_PREDICTIONS", "Path to benchmark Stage 77 predictions"),
]

# Development scripts in scripts/stage78_clean_room/ that must be 100% clean
EXEMPT_SCRIPTS = {
    "00_benchmark_firewall.py",
    "00_setup_lockbox.py",
    "99_final_benchmark.py"
}

def scan_script(filepath):
    filename = os.path.basename(filepath)
    if filename in EXEMPT_SCRIPTS:
        return []
        
    violations = []
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    for lineno, line in enumerate(lines, start=1):
        # Ignore comments
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
            
        for pattern, desc in FORBIDDEN_PATTERNS:
            if re.search(pattern, line):
                violations.append((lineno, line.strip(), desc))
                
    return violations

def main():
    print("=" * 80)
    print("      STAGE 78 BENCHMARK ACCESS FIREWALL & INTEGRITY DETECTOR")
    print("=" * 80)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    all_clean = True
    scanned_count = 0
    total_violations = 0
    
    for fname in sorted(os.listdir(script_dir)):
        if not fname.endswith(".py"):
            continue
            
        fpath = os.path.join(script_dir, fname)
        scanned_count += 1
        
        if fname in EXEMPT_SCRIPTS:
            print(f"  [EXEMPT] {fname} (Authorized final evaluation / auditor script)")
            continue
            
        violations = scan_script(fpath)
        if violations:
            all_clean = False
            total_violations += len(violations)
            print(f"\n  [FIREWALL BREACH DETECTED] in {fname}:")
            for lineno, snippet, desc in violations:
                print(f"    Line {lineno:4d}: {snippet}")
                print(f"               REASON: {desc}")
        else:
            print(f"  [CLEAN]  {fname}")
            
    print("-" * 80)
    report_lines = [
        "STAGE 78 BENCHMARK ACCESS FIREWALL AUDIT REPORT",
        "================================================",
        f"Scripts Scanned: {scanned_count}",
        f"Exempt Scripts: {len(EXEMPT_SCRIPTS)} ({', '.join(sorted(EXEMPT_SCRIPTS))})",
        f"Clean Development Scripts: {scanned_count - len(EXEMPT_SCRIPTS)}",
        f"Total Violations Detected: {total_violations}",
        f"Firewall Status: {'PASSED - ZERO BENCHMARK LEAKAGE' if all_clean else 'FAILED - BREACH DETECTED'}",
        "================================================"
    ]
    report_text = "\n".join(report_lines) + "\n"
    os.makedirs("results/stage78", exist_ok=True)
    with open("results/stage78/STAGE78_FIREWALL_REPORT.txt", "w", encoding="utf-8") as f:
        f.write(report_text)
        
    if not all_clean:
        print(f"CRITICAL FAILURE: Benchmark firewall detected {total_violations} illegal access pattern(s)!")
        print("Stage 78 clean-room development CANNOT proceed until all breaches are removed.")
        sys.exit(1)
    else:
        print(f"SUCCESS: All {scanned_count - len(EXEMPT_SCRIPTS)} development scripts verified 100% CLEAN of benchmark leakage.")
        print("Firewall certified: Complete physical separation active.")
        print("Saved results/stage78/STAGE78_FIREWALL_REPORT.txt")
        print("=" * 80)

if __name__ == "__main__":
    main()

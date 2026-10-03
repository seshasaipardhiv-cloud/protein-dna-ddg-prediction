"""
00_environment_audit.py
Audit computational environment, Python libraries, external structural tools,
and hardware resources for the structural perturbation prediction project.
"""

import sys
import os
import platform
import shutil
import subprocess
import json
from pathlib import Path

def check_command(cmd):
    path = shutil.which(cmd)
    if path:
        return True, path
    return False, None

def audit_environment():
    report = []
    report.append("=" * 70)
    report.append("ENVIRONMENT AUDIT: STRUCTURAL PERTURBATION PREDICTION")
    report.append("=" * 70)

    # 1. System & Python
    report.append("\n[1] SYSTEM & PYTHON")
    report.append(f"  OS: {platform.system()} {platform.release()} ({platform.version()})")
    report.append(f"  Machine: {platform.machine()}, Architecture: {platform.architecture()[0]}")
    report.append(f"  Python executable: {sys.executable}")
    report.append(f"  Python version: {sys.version.split()[0]}")

    # 2. Hardware Resources
    report.append("\n[2] HARDWARE RESOURCES")
    report.append(f"  CPU Count (logical): {os.cpu_count()}")
    try:
        import psutil
        mem = psutil.virtual_memory()
        report.append(f"  RAM Total: {mem.total / (1024**3):.2f} GB, Available: {mem.available / (1024**3):.2f} GB")
        disk = psutil.disk_usage(os.getcwd())
        report.append(f"  Disk Total: {disk.total / (1024**3):.2f} GB, Free: {disk.free / (1024**3):.2f} GB")
    except ImportError:
        report.append("  psutil not installed; memory details omitted.")

    # Check GPU via nvidia-smi
    has_nvidia_smi, smi_path = check_command("nvidia-smi")
    if has_nvidia_smi:
        try:
            res = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=5)
            report.append(f"  GPU (nvidia-smi): {res.stdout.strip()}")
        except Exception as e:
            report.append(f"  GPU query failed: {e}")
    else:
        report.append("  nvidia-smi: Not found in PATH")

    # 3. Structural Biology & Scientific Python Libraries
    report.append("\n[3] PYTHON PACKAGES (STRUCTURAL & ML)")
    packages_to_check = [
        "numpy",
        "scipy",
        "pandas",
        "Bio",           # Biopython
        "freesasa",
        "sklearn",
        "lightgbm",
        "xgboost",
        "catboost",
        "torch",
        "torch_geometric",
        "pyarrow",
        "networkx",
        "matplotlib",
        "seaborn"
    ]

    env_status = {}
    for pkg in packages_to_check:
        try:
            mod = __import__(pkg)
            version = getattr(mod, "__version__", "installed (no __version__)")
            report.append(f"  [OK] {pkg:<18}: {version}")
            env_status[pkg] = {"installed": True, "version": str(version)}
        except ImportError:
            report.append(f"  [MISSING] {pkg:<14}: Not installed")
            env_status[pkg] = {"installed": False, "version": None}

    # BioPython capability check
    report.append("\n[4] BIOPYTHON CAPABILITIES")
    try:
        from Bio.PDB import PDBParser, MMCIFParser, Superimposer, NeighborSearch, Selection
        report.append("  [OK] Bio.PDB core modules available (PDBParser, MMCIFParser, Superimposer, NeighborSearch)")
    except Exception as e:
        report.append(f"  [ERROR] Bio.PDB import issue: {e}")

    # freesasa capability check
    report.append("\n[5] FREESASA CAPABILITIES")
    try:
        import freesasa
        # quick dummy check
        clf = freesasa.Classifier()
        report.append(f"  [OK] freesasa Classifier operational")
    except Exception as e:
        report.append(f"  [ERROR] freesasa test issue: {e}")

    # 4. External Binaries / Tools
    report.append("\n[6] EXTERNAL BINARIES")
    binaries = [
        "mmseqs",
        "dssp",
        "mkdssp",
        "foldx",
        "rosetta",
        "obabel",
        "blastp",
        "clustalo"
    ]
    for b in binaries:
        found, p = check_command(b)
        if found:
            report.append(f"  [OK] {b:<12}: Found at {p}")
        else:
            report.append(f"  [NOT FOUND] {b:<8}: Not in PATH")

    # Check local repo specific binaries
    local_mmseqs = Path("external/mmseqs/bin/mmseqs.exe")
    if local_mmseqs.exists():
        report.append(f"  [LOCAL] mmseqs binary present at {local_mmseqs}")
        try:
            res = subprocess.run([str(local_mmseqs), "version"], capture_output=True, text=True, timeout=5)
            report.append(f"          version output: {res.stdout.strip()}")
        except Exception as e:
            report.append(f"          execution test: failed ({e})")

    report_text = "\n".join(report)
    print(report_text)

    # Save to reports/structural
    out_dir = Path("reports/structural")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "00_environment_audit.txt"
    out_file.write_text(report_text, encoding="utf-8")
    print(f"\nSaved environment audit to {out_file}")

    json_file = out_dir / "00_environment_audit.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump({
            "os": f"{platform.system()} {platform.release()}",
            "python": sys.version,
            "packages": env_status
        }, f, indent=2)

if __name__ == "__main__":
    audit_environment()

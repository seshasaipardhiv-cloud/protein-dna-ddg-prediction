"""
Stage 77 - Root Workspace Runner
Executes the Stage 77 master pipeline.
"""
import os
import sys
import subprocess

def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    master_script = os.path.join(root_dir, "scripts", "stage77_structural_ensemble_breakthrough", "run_stage77_pipeline.py")
    res = subprocess.run([sys.executable, master_script], cwd=root_dir)
    sys.exit(res.returncode)

if __name__ == "__main__":
    main()

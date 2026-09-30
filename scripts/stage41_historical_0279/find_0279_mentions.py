"""
Stage 41 - Detailed Forensic Scan of Historical ~0.279 Results
"""

import os
import re
import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

regex = re.compile(r"(\b0\.27[89]\d*|\b0\.280\d*)")

def find_metric_occurrences():
    results = []
    for folder in ["results", "reports", "scripts"]:
        base = PROJECT_ROOT / folder
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if "stage41" in str(p):
                continue
            if p.is_file() and p.suffix in [".csv", ".json", ".txt", ".md", ".py"]:
                try:
                    with open(p, "r", encoding="utf-8", errors="ignore") as f:
                        lines = f.readlines()
                    for idx, line in enumerate(lines, 1):
                        matches = regex.findall(line)
                        if matches:
                            lower = line.lower()
                            if any(w in lower for w in ["r2", "r²", "sse", "score", "metric", "stage", "alpha", "bench", "baseline", "candidate", "model", "oof", "pearson", "delta", "unconstrained"]):
                                results.append({
                                    "file": str(p.relative_to(PROJECT_ROOT)),
                                    "line_num": idx,
                                    "matches": matches,
                                    "line": line.strip()
                                })
                except Exception as e:
                    pass
    return results

if __name__ == "__main__":
    occurrences = find_metric_occurrences()
    print(f"Found {len(occurrences)} metric occurrences.")
    for occ in occurrences:
        print(f"[{occ['file']}:{occ['line_num']}] -> {occ['line']}")

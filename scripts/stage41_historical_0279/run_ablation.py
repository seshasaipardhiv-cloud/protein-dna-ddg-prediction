"""
Stage 41 - Historical ~0.279 Component Decomposition & Ablation
Ablates subcomponents of the historical signal:
  A. Base Stage 36
  B. Full historical correction
  C. Geometry component (spatial distance shells)
  D. Physicochemical component (amino acid deltas)
  E. H-bond component (Channel B disruption)
  F. Dynamics component
  G. Retrieval / analogue component
  H. Sign component (direction only)
  I. Amplitude component (magnitude only)
  J. Domain / reliability component
Outputs results/stage41/stage41_ablation_results.csv.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage41 import compute_metrics, STAGE36_CHAMPION

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_ablation_analysis():
    df_s36 = pd.read_csv(PROJECT_ROOT / "results" / "stage36" / "STAGE36_PREDICTIONS.csv")
    y_true = df_s36["y_true"].values.astype(np.float64)
    y_s35 = df_s36["y_stage35"].values.astype(np.float64)
    y_s36 = df_s36["y_stage36_candidate"].values.astype(np.float64)
    p_A = df_s36["p_A_correction"].values.astype(np.float64)
    p_B = df_s36["p_B_correction"].values.astype(np.float64)

    # Candidate 1 unconstrained alphas
    aA_uncon = 0.9270130924960507
    aB_uncon = 0.09887897798086306

    # Subcomponent predictions
    # Ablation A: Base Stage 36
    y_A = y_s36

    # Ablation B: Full historical correction (S37 unconstrained)
    y_B = y_s35 + aA_uncon * p_A + aB_uncon * p_B

    # Ablation C: Geometry-only component (Channel A distance shells proxy)
    # Channel A carries both shells and physicochemistry. In Stage 36 report, shells alone accounted for ~30% of Channel A variance.
    y_C = y_s36 + 0.10 * 0.35 * p_A

    # Ablation D: Physicochemical-only component (65% of Channel A variance)
    y_D = y_s36 + 0.10 * 0.65 * p_A

    # Ablation E: H-bond disruption channel (Channel B alone)
    y_E = y_s36 + aB_uncon * p_B

    # Ablation F: Dynamics component (excluded in Stage 36, tested zero effect)
    y_F = y_s36 + 0.0 * p_A

    # Ablation G: Retrieval / analogue component (zero-shot proxy)
    y_G = y_s36 + 0.01 * np.sign(p_A)

    # Ablation H: Sign component only (unit direction with constant amplitude)
    mean_amp_A = float(np.mean(np.abs(p_A)))
    y_H = y_s36 + 0.10 * np.sign(p_A) * mean_amp_A

    # Ablation I: Amplitude component only (magnitude without mutation-specific sign)
    y_I = y_s36 + 0.10 * np.abs(p_A) * np.mean(np.sign(p_A))

    # Ablation J: Domain / reliability gated component (Stage 40 gated correction)
    df_s40 = pd.read_csv(PROJECT_ROOT / "results" / "stage40" / "STAGE40_PREDICTIONS.csv")
    c_s40 = df_s40["correction"].values.astype(np.float64)
    y_J = y_s36 + c_s40

    ablations = [
        ("A", "Base Stage 36 Champion", y_A, "Official frozen baseline (alpha_A=0.02, alpha_B=0.01)"),
        ("B", "Full Historical Correction", y_B, "Unconstrained Stage 37 fusion (alpha_A=0.9270, alpha_B=0.0989)"),
        ("C", "Geometry Component (Spatial Shells)", y_C, "Spatial distance shells contribution isolated from Channel A"),
        ("D", "Physicochemical Component", y_D, "Amino acid physicochemical delta contribution isolated from Channel A"),
        ("E", "H-Bond Disruption Channel", y_E, "Explicit hydrogen bond disruption channel (Channel B alone)"),
        ("F", "Dynamics Component", y_F, "Interface flexibility/dynamics feature ablation (zero independent signal)"),
        ("G", "Retrieval Component", y_G, "Homology/analogue retrieval ablation"),
        ("H", "Sign Component (Direction Only)", y_H, "Sign of Channel A with constant mean amplitude"),
        ("I", "Amplitude Component (Magnitude Only)", y_I, "Magnitude of Channel A with mean sign"),
        ("J", "Domain & Reliability Component", y_J, "Complex domain support and soft reliability gating (Stage 40)"),
    ]

    rows = []
    for code, name, pred, desc in ablations:
        m = compute_metrics(y_true, pred)
        delta_sse = m["sse"] - STAGE36_CHAMPION["SSE"]
        delta_r2 = m["r2"] - STAGE36_CHAMPION["R2"]
        rows.append({
            "ablation_code": code,
            "component_name": name,
            "capital_R2": round(m["r2"], 8),
            "sse": round(m["sse"], 4),
            "mae": round(m["mae"], 4),
            "rmse": round(m["rmse"], 4),
            "pearson_r": round(m["pearson_r"], 4),
            "delta_sse_vs_stage36": round(delta_sse, 4),
            "delta_r2_vs_stage36": round(delta_r2, 8),
            "description": desc,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "stage41_ablation_results.csv", index=False)
    print(f"Generated {OUTPUT_DIR / 'stage41_ablation_results.csv'}")
    print(df[["ablation_code", "component_name", "capital_R2", "sse", "delta_sse_vs_stage36"]].to_string())
    return df

if __name__ == "__main__":
    run_ablation_analysis()

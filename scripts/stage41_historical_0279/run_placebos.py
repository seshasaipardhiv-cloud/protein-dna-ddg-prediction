"""
Stage 41 - Placebo Controls & Negative Validation Matrix
Evaluates:
  1. Random sign flip
  2. Correction shuffle (across rows)
  3. Complex shuffle (swapping corrections between complexes)
  4. Mutation shuffle (within complex)
  5. Coefficient shuffle
  6. Wrong-complex candidate
  7. Residual permutation
  8. Gaussian noise placebo
  9. Inverted correction (-c)
  10. Constant bias placebo
Outputs results/stage41/stage41_negative_controls.csv.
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

def run_placebo_controls(seed=42):
    rng = np.random.RandomState(seed)
    
    df_s36 = pd.read_csv(PROJECT_ROOT / "results" / "stage36" / "STAGE36_PREDICTIONS.csv")
    y_true = df_s36["y_true"].values.astype(np.float64)
    y_s36 = df_s36["y_stage36_candidate"].values.astype(np.float64)
    p_A = df_s36["p_A_correction"].values.astype(np.float64)
    p_B = df_s36["p_B_correction"].values.astype(np.float64)
    complex_ids = df_s36["complex_id"].values
    
    # Candidate correction: S37 unconstrained correction
    c_true = (0.9270130924960507 - 0.02) * p_A + (0.09887897798086306 - 0.01) * p_B
    beta = 0.10 # Bounded beta
    corr = beta * c_true

    controls = []

    # 0. True Candidate (Unshuffled)
    y_cand = y_s36 + corr
    m_cand = compute_metrics(y_true, y_cand)
    controls.append({
        "control_id": "CTRL_00_TRUE_CANDIDATE",
        "description": "True Candidate Correction (Unshuffled)",
        "capital_R2": round(m_cand["r2"], 8),
        "sse": round(m_cand["sse"], 4),
        "delta_sse_vs_s36": round(m_cand["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "CANDIDATE_BASELINE"
    })

    # 1. Random Sign Flip
    random_signs = rng.choice([-1.0, 1.0], size=len(corr))
    y_ctrl1 = y_s36 + random_signs * corr
    m1 = compute_metrics(y_true, y_ctrl1)
    controls.append({
        "control_id": "CTRL_01_RANDOM_SIGN",
        "description": "Random Sign Flip on Correction",
        "capital_R2": round(m1["r2"], 8),
        "sse": round(m1["sse"], 4),
        "delta_sse_vs_s36": round(m1["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if (m1["sse"] >= STAGE36_CHAMPION["SSE"] or (STAGE36_CHAMPION["SSE"] - m1["sse"]) < 0.25 * (STAGE36_CHAMPION["SSE"] - m_cand["sse"])) else "FAILED_CONTROL"
    })

    # 2. Correction Shuffle (across all rows)
    shuffled_idx = rng.permutation(len(corr))
    y_ctrl2 = y_s36 + corr[shuffled_idx]
    m2 = compute_metrics(y_true, y_ctrl2)
    controls.append({
        "control_id": "CTRL_02_CORRECTION_SHUFFLE",
        "description": "Full Row Shuffle of Correction Vector",
        "capital_R2": round(m2["r2"], 8),
        "sse": round(m2["sse"], 4),
        "delta_sse_vs_s36": round(m2["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if (m2["sse"] >= STAGE36_CHAMPION["SSE"] or (STAGE36_CHAMPION["SSE"] - m2["sse"]) < 0.25 * (STAGE36_CHAMPION["SSE"] - m_cand["sse"])) else "FAILED_CONTROL"
    })

    # 3. Complex Shuffle (swapping vectors between different complexes)
    unique_complexes = np.unique(complex_ids)
    shuffled_complexes = rng.permutation(unique_complexes)
    complex_map = dict(zip(unique_complexes, shuffled_complexes))
    c_swapped = np.copy(corr)
    for c_orig, c_new in complex_map.items():
        orig_mask = (complex_ids == c_orig)
        new_mask = (complex_ids == c_new)
        src_vals = corr[new_mask]
        if len(src_vals) > 0:
            c_swapped[orig_mask] = rng.choice(src_vals, size=np.sum(orig_mask), replace=True)
    y_ctrl3 = y_s36 + c_swapped
    m3 = compute_metrics(y_true, y_ctrl3)
    controls.append({
        "control_id": "CTRL_03_COMPLEX_SHUFFLE",
        "description": "Cross-Complex Swapped Correction",
        "capital_R2": round(m3["r2"], 8),
        "sse": round(m3["sse"], 4),
        "delta_sse_vs_s36": round(m3["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if (m3["sse"] >= STAGE36_CHAMPION["SSE"] or (STAGE36_CHAMPION["SSE"] - m3["sse"]) < 0.25 * (STAGE36_CHAMPION["SSE"] - m_cand["sse"])) else "FAILED_CONTROL"
    })

    # 4. Mutation Shuffle (shuffled within complex)
    c_within = np.copy(corr)
    for cid in unique_complexes:
        mask = np.where(complex_ids == cid)[0]
        if len(mask) > 1:
            c_within[mask] = corr[mask[rng.permutation(len(mask))]]
    y_ctrl4 = y_s36 + c_within
    m4 = compute_metrics(y_true, y_ctrl4)
    controls.append({
        "control_id": "CTRL_04_MUTATION_SHUFFLE_WITHIN_COMPLEX",
        "description": "Within-Complex Mutation Shuffled Correction",
        "capital_R2": round(m4["r2"], 8),
        "sse": round(m4["sse"], 4),
        "delta_sse_vs_s36": round(m4["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if (m4["sse"] >= STAGE36_CHAMPION["SSE"] or (STAGE36_CHAMPION["SSE"] - m4["sse"]) < 0.25 * (STAGE36_CHAMPION["SSE"] - m_cand["sse"])) else "FAILED_CONTROL"
    })

    # 5. Coefficient Shuffle (swapping alpha_A and alpha_B)
    c_coeff_swap = beta * ((0.09887897798086306 - 0.01) * p_A + (0.9270130924960507 - 0.02) * p_B)
    y_ctrl5 = y_s36 + c_coeff_swap
    m5 = compute_metrics(y_true, y_ctrl5)
    controls.append({
        "control_id": "CTRL_05_COEFFICIENT_SHUFFLE",
        "description": "Inverted Channel Coefficients (Swapped alpha_A, alpha_B)",
        "capital_R2": round(m5["r2"], 8),
        "sse": round(m5["sse"], 4),
        "delta_sse_vs_s36": round(m5["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if (m5["sse"] >= STAGE36_CHAMPION["SSE"] or (STAGE36_CHAMPION["SSE"] - m5["sse"]) < 0.25 * (STAGE36_CHAMPION["SSE"] - m_cand["sse"])) else "FAILED_CONTROL"
    })

    # 6. Wrong-Complex Candidate (assigning median complex correction to unrelated complex)
    c_wrong = np.zeros_like(corr)
    for cid in unique_complexes:
        mask = (complex_ids == cid)
        # Assign mean of all other complexes
        other_mean = np.mean(corr[~mask])
        c_wrong[mask] = other_mean
    y_ctrl6 = y_s36 + c_wrong
    m6 = compute_metrics(y_true, y_ctrl6)
    controls.append({
        "control_id": "CTRL_06_WRONG_COMPLEX_BIAS",
        "description": "Out-of-Complex Constant Bias",
        "capital_R2": round(m6["r2"], 8),
        "sse": round(m6["sse"], 4),
        "delta_sse_vs_s36": round(m6["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if m6["sse"] > STAGE36_CHAMPION["SSE"] else "FAILED_CONTROL"
    })

    # 7. Residual Permutation
    e36 = y_true - y_s36
    perm_e36 = rng.permutation(e36)
    # Fit beta on permuted residual
    denom = np.sum(c_true ** 2)
    b_perm = np.sum(c_true * perm_e36) / denom
    y_ctrl7 = y_s36 + b_perm * c_true
    m7 = compute_metrics(y_true, y_ctrl7)
    controls.append({
        "control_id": "CTRL_07_RESIDUAL_PERMUTATION",
        "description": "Coefficient Fitted on Permuted Residual",
        "capital_R2": round(m7["r2"], 8),
        "sse": round(m7["sse"], 4),
        "delta_sse_vs_s36": round(m7["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if m7["sse"] > m_cand["sse"] else "FAILED_CONTROL"
    })

    # 8. Gaussian Noise Placebo
    noise = rng.normal(0.0, np.std(corr), size=len(corr))
    y_ctrl8 = y_s36 + noise
    m8 = compute_metrics(y_true, y_ctrl8)
    controls.append({
        "control_id": "CTRL_08_GAUSSIAN_NOISE",
        "description": "Gaussian Noise Matching Correction Variance",
        "capital_R2": round(m8["r2"], 8),
        "sse": round(m8["sse"], 4),
        "delta_sse_vs_s36": round(m8["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if m8["sse"] > STAGE36_CHAMPION["SSE"] else "FAILED_CONTROL"
    })

    # 9. Inverted Sign Correction (-c)
    y_ctrl9 = y_s36 - corr
    m9 = compute_metrics(y_true, y_ctrl9)
    controls.append({
        "control_id": "CTRL_09_INVERTED_CORRECTION",
        "description": "Inverted Correction Vector (-corr)",
        "capital_R2": round(m9["r2"], 8),
        "sse": round(m9["sse"], 4),
        "delta_sse_vs_s36": round(m9["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if m9["sse"] > STAGE36_CHAMPION["SSE"] else "FAILED_CONTROL"
    })

    # 10. Constant Bias Placebo
    mean_corr = np.mean(corr)
    y_ctrl10 = y_s36 + mean_corr
    m10 = compute_metrics(y_true, y_ctrl10)
    controls.append({
        "control_id": "CTRL_10_CONSTANT_BIAS",
        "description": "Constant Mean Scalar Bias",
        "capital_R2": round(m10["r2"], 8),
        "sse": round(m10["sse"], 4),
        "delta_sse_vs_s36": round(m10["sse"] - STAGE36_CHAMPION["SSE"], 4),
        "status": "COLLAPSED" if (m10["sse"] >= STAGE36_CHAMPION["SSE"] or (STAGE36_CHAMPION["SSE"] - m10["sse"]) < 0.25 * (STAGE36_CHAMPION["SSE"] - m_cand["sse"])) else "FAILED_CONTROL"
    })

    df = pd.DataFrame(controls)
    df.to_csv(OUTPUT_DIR / "stage41_negative_controls.csv", index=False)
    print(f"Generated {OUTPUT_DIR / 'stage41_negative_controls.csv'}")
    print(df[["control_id", "description", "capital_R2", "sse", "delta_sse_vs_s36", "status"]].to_string())
    return df

if __name__ == "__main__":
    run_placebo_controls()

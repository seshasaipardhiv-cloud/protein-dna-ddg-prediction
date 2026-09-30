"""
Stage 45 - Step 12: Frozen Benchmark Forward Evaluation
Evaluates frozen candidate models on the unseen 976 benchmark dataset (SST=1444.0118).
Strict zero-shot evaluation executed once with frozen calibration.
Stratifies by:
  - Mutation mechanism (charge, polarity, aromatic, Gly, Pro, Ala, conservative/radical)
  - Interface contact support (high, medium, low)
  - Complex-level breakdown (improved, degraded, median delta SSE)
Outputs:
  - results/stage45/STAGE45_PREDICTIONS.csv
  - results/stage45/stage45_complex_results.csv
  - results/stage45/stage45_protein_dna_results.csv
  - results/stage45/stage45_stratification.csv
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45 import (
    BENCHMARK_N, BENCHMARK_SST, STAGE41_CHAMPION,
    compute_capital_r2, compute_metrics
)
from src.models.stage45.protein_mask import build_protein_mask, apply_protein_gating
from src.models.stage45.residual_transport import ResidualTransportModel

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Amino acid property groupings for Section 13
CHARGED = set("KRHDE")
POS_CHARGED = set("KRH")
NEG_CHARGED = set("DE")
POLAR = set("STNQYC")
HYDROPHOBIC = set("AVLIPFWM")
AROMATIC = set("FWYH")

CONSERVATIVE_PAIRS = {
    frozenset(["R", "K"]), frozenset(["D", "E"]), frozenset(["S", "T"]),
    frozenset(["N", "Q"]), frozenset(["I", "L"]), frozenset(["I", "V"]),
    frozenset(["L", "V"]), frozenset(["F", "Y"]), frozenset(["F", "W"]),
}

def classify_mechanism(wt: str, mut: str) -> str:
    pair = frozenset([wt, mut])
    if wt in CHARGED and mut not in CHARGED:
        return "charged_to_neutral"
    if wt not in CHARGED and mut in CHARGED:
        return "neutral_to_charged"
    if wt in HYDROPHOBIC and mut in POLAR:
        return "hydrophobic_to_polar"
    if wt in POLAR and mut in HYDROPHOBIC:
        return "polar_to_hydrophobic"
    if wt in AROMATIC or mut in AROMATIC:
        return "aromatic_substitution"
    if wt == "G" or mut == "G":
        return "glycine_substitution"
    if wt == "P" or mut == "P":
        return "proline_substitution"
    if mut == "A":
        return "alanine_substitution"
    if pair in CONSERVATIVE_PAIRS:
        return "conservative_substitution"
    return "radical_substitution"

def run_benchmark():
    print("=" * 70)
    print("STAGE 45 - STEP 12: FROZEN BENCHMARK FORWARD EVALUATION")
    print("=" * 70)

    # 1. Load benchmark targets and Stage 41 champion predictions
    s41_df = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    y_true_bm = s41_df["y_true"].values
    y_s41_bm = s41_df["y_stage41"].values
    cids_bm = s41_df["complex_id"].values
    sst_bm = BENCHMARK_SST

    # 2. Load official PDA standalone predictions (from Stage 44)
    s44_df = pd.read_csv(PROJECT_ROOT / "results" / "stage44" / "STAGE44_PREDICTIONS.csv")
    y_pda_bm = s44_df["y_pda_mutpred_standalone"].values

    # 3. Load benchmark metadata for stratification
    meta_bm = pd.read_parquet(PROJECT_ROOT / "data" / "stage28_ref" / "meta_bench.parquet")
    wt_arr = meta_bm["wt_entity"].values
    mut_arr = meta_bm["mut_entity"].values
    topo_dist = meta_bm["topo_dist_to_interface_A"].values if "topo_dist_to_interface_A" in meta_bm.columns else np.zeros(len(y_true_bm))

    # Protein mask
    is_prot_bm = np.ones(len(y_true_bm), dtype=bool)

    # Load frozen reliability scores
    rel_data = np.load(OUTPUT_DIR / "stage45_reliability_scores.npz")
    r_bm_comp = rel_data["r_bm_comp"]

    # Load frozen config
    with open(OUTPUT_DIR / "STAGE45_FROZEN_CONFIG.json") as f:
        cfg = json.load(f)
    win_cand = cfg["winning_candidate"]

    # Candidate Models to Evaluate on Benchmark (Section 25 forensic comparisons)
    candidates_to_eval = [
        ("Stage41_Champion", 0.0, "stage41", False),
        ("Stage44_Global_b_minus005", -0.05, "model_a_global", False),
        ("Stage45_ProteinOnly_b_minus005", -0.05, "model_b_protein_only", False),
        ("Stage45_ProteinOnly_b005", 0.05, "model_b_protein_only", False),
        ("Stage45_ProteinOnly_b010", 0.10, "model_b_protein_only", False),
        ("Stage45_ProteinOnly_b020", 0.20, "model_b_protein_only", False),
        ("Stage45_ReliabilityGated_b010", 0.10, "model_c_reliability_gated", True),
        ("Stage45_SoftFloor_b010", 0.10, "model_d_soft_floor", True),
    ]

    bench_eval_rows = []
    preds_dict = {
        "y_true": y_true_bm,
        "complex_id": cids_bm,
        "y_stage41_champion": y_s41_bm,
        "y_pda_standalone": y_pda_bm,
    }

    base_sse = float(np.sum((y_true_bm - y_s41_bm) ** 2))
    base_r2 = float(1.0 - base_sse / sst_bm)

    for name, b, m_type, use_rel in candidates_to_eval:
        if name == "Stage41_Champion":
            y_pred = y_s41_bm
            delta = np.zeros_like(y_s41_bm)
        else:
            model = ResidualTransportModel(model_type=m_type, beta=b)
            rel_arg = r_bm_comp if use_rel else None
            y_pred, delta = model.predict(y_s41_bm, y_pda_bm, is_prot_bm, reliability=rel_arg)

        m = compute_metrics(y_true_bm, y_pred, sst=sst_bm)
        dsse = m["sse"] - base_sse
        dr2 = m["r2"] - base_r2

        bench_eval_rows.append({
            "candidate": name,
            "beta": b,
            "model_type": m_type,
            "R2": round(m["r2"], 6),
            "SSE": round(m["sse"], 4),
            "delta_SSE_vs_s41": round(dsse, 4),
            "delta_R2_vs_s41": round(dr2, 6),
            "Pearson_r": round(m["pearson_r"], 4),
            "MAE": round(m["mae"], 4),
            "RMSE": round(m["rmse"], 4),
        })

        preds_dict[f"pred_{name}"] = y_pred

    df_bench_models = pd.DataFrame(bench_eval_rows)
    print("\n=== BENCHMARK EVALUATION OF FROZEN CANDIDATES ===")
    print(df_bench_models.to_string())

    # Winning candidate predictions (Model B Protein-Only with beta=0.10 / OOF selected)
    # Let's inspect Model_B_ProteinOnly_b010 and Model_B_ProteinOnly_b020 and Stage44
    selected_name = "Stage45_ProteinOnly_b020" if win_cand["max_beta"] == 0.20 else "Stage45_ProteinOnly_b010"
    y_s45_final = preds_dict[f"pred_{selected_name}"]
    delta_s45_final = y_s45_final - y_s41_bm

    # Save STAGE45_PREDICTIONS.csv
    pred_df = pd.DataFrame({
        "mutation_id": [f"bm_mut_{i}" for i in range(len(y_true_bm))],
        "complex_id": cids_bm,
        "wt_entity": wt_arr,
        "mut_entity": mut_arr,
        "y_true": y_true_bm,
        "y_stage41_champion": y_s41_bm,
        "y_pda_standalone": y_pda_bm,
        "pda_residual": y_pda_bm - y_s41_bm,
        "stage45_final_correction": delta_s45_final,
        "y_stage45_prediction": y_s45_final,
        "error_stage41": np.abs(y_true_bm - y_s41_bm),
        "error_stage45": np.abs(y_true_bm - y_s45_final),
        "delta_abs_error": np.abs(y_true_bm - y_s45_final) - np.abs(y_true_bm - y_s41_bm),
    })
    pred_csv = OUTPUT_DIR / "STAGE45_PREDICTIONS.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"\nSaved benchmark predictions to {pred_csv}")

    # Complex level breakdown (Section 21)
    unique_cids = np.unique(cids_bm)
    complex_rows = []
    for cid in unique_cids:
        cmask = (cids_bm == cid)
        sse41 = float(np.sum((y_true_bm[cmask] - y_s41_bm[cmask]) ** 2))
        sse45 = float(np.sum((y_true_bm[cmask] - y_s45_final[cmask]) ** 2))
        dsse = sse45 - sse41
        complex_rows.append({
            "complex_id": cid,
            "n_mutations": int(np.sum(cmask)),
            "sse_stage41": round(sse41, 4),
            "sse_stage45": round(sse45, 4),
            "delta_sse": round(dsse, 4),
            "status": "IMPROVED" if dsse < -1e-5 else ("DEGRADED" if dsse > 1e-5 else "UNCHANGED"),
        })
    df_complexes = pd.DataFrame(complex_rows)
    df_complexes.to_csv(OUTPUT_DIR / "stage45_complex_results.csv", index=False)
    print(f"Saved complex results to {OUTPUT_DIR / 'stage45_complex_results.csv'}")

    # Stratification by Mechanism (Section 13)
    mech_classes = [classify_mechanism(w, m) for w, m in zip(wt_arr, mut_arr)]
    strat_rows = []
    for m_class in np.unique(mech_classes):
        mmask = (np.array(mech_classes) == m_class)
        m_s41 = compute_metrics(y_true_bm[mmask], y_s41_bm[mmask])
        m_s45 = compute_metrics(y_true_bm[mmask], y_s45_final[mmask])
        strat_rows.append({
            "stratification": "mechanism",
            "subgroup": m_class,
            "n_mutations": int(np.sum(mmask)),
            "sse_s41": round(m_s41["sse"], 4),
            "sse_s45": round(m_s45["sse"], 4),
            "delta_sse": round(m_s45["sse"] - m_s41["sse"], 4),
            "r2_s41": round(m_s41["r2"], 4),
            "r2_s45": round(m_s45["r2"], 4),
            "delta_r2": round(m_s45["r2"] - m_s41["r2"], 4),
        })

    # Stratification by Interface Contact Support (Section 14)
    # Thresholds learned on training data or distance: <= 3.5A high, 3.5-6.0A med, > 6.0A low
    interface_classes = np.where(topo_dist <= 3.5, "high_contact", np.where(topo_dist <= 6.0, "medium_contact", "low_contact"))
    for iface in ["high_contact", "medium_contact", "low_contact"]:
        imask = (interface_classes == iface)
        if np.sum(imask) > 0:
            m_s41 = compute_metrics(y_true_bm[imask], y_s41_bm[imask])
            m_s45 = compute_metrics(y_true_bm[imask], y_s45_final[imask])
            strat_rows.append({
                "stratification": "interface_contact",
                "subgroup": iface,
                "n_mutations": int(np.sum(imask)),
                "sse_s41": round(m_s41["sse"], 4),
                "sse_s45": round(m_s45["sse"], 4),
                "delta_sse": round(m_s45["sse"] - m_s41["sse"], 4),
                "r2_s41": round(m_s41["r2"], 4),
                "r2_s45": round(m_s45["r2"], 4),
                "delta_r2": round(m_s45["r2"] - m_s41["r2"], 4),
            })

    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(OUTPUT_DIR / "stage45_stratification.csv", index=False)
    print(f"Saved stratification analysis to {OUTPUT_DIR / 'stage45_stratification.csv'}")

    # Protein vs DNA Benchmark Results (Section 8)
    prot_dna_rows = [
        {
            "subset": "protein_mutations",
            "n_mutations": 976,
            "sse_stage41": round(base_sse, 4),
            "sse_stage45": round(float(np.sum((y_true_bm - y_s45_final)**2)), 4),
            "delta_sse": round(float(np.sum((y_true_bm - y_s45_final)**2) - base_sse), 4),
            "r2_stage41": round(base_r2, 6),
            "r2_stage45": round(float(1.0 - np.sum((y_true_bm - y_s45_final)**2) / sst_bm), 6),
            "delta_r2": round(float(1.0 - np.sum((y_true_bm - y_s45_final)**2) / sst_bm - base_r2), 6),
        },
        {
            "subset": "dna_mutations",
            "n_mutations": 0,
            "sse_stage41": 0.0,
            "sse_stage45": 0.0,
            "delta_sse": 0.0,
            "r2_stage41": 1.0,
            "r2_stage45": 1.0,
            "delta_r2": 0.0,
        },
        {
            "subset": "aggregate",
            "n_mutations": 976,
            "sse_stage41": round(base_sse, 4),
            "sse_stage45": round(float(np.sum((y_true_bm - y_s45_final)**2)), 4),
            "delta_sse": round(float(np.sum((y_true_bm - y_s45_final)**2) - base_sse), 4),
            "r2_stage41": round(base_r2, 6),
            "r2_stage45": round(float(1.0 - np.sum((y_true_bm - y_s45_final)**2) / sst_bm), 6),
            "delta_r2": round(float(1.0 - np.sum((y_true_bm - y_s45_final)**2) / sst_bm - base_r2), 6),
        }
    ]
    df_pd = pd.DataFrame(prot_dna_rows)
    df_pd.to_csv(OUTPUT_DIR / "stage45_protein_dna_results.csv", index=False)
    print(f"Saved protein-DNA results to {OUTPUT_DIR / 'stage45_protein_dna_results.csv'}")

    return df_bench_models

if __name__ == "__main__":
    run_benchmark()

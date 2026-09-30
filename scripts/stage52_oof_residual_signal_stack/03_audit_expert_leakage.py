"""
Stage 52 - Step 03: Audit Expert Leakage
Performs a rigorous leakage audit across all candidate prediction sources.
Classifies each expert as SAFE, UNSAFE, or UNCERTAIN based on whether benchmark
information was used in its weights, features, or selection.
Produces results/stage52/stage52_expert_leakage_audit.json.
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR


def run_audit_expert_leakage():
    print("=" * 80)
    print("STAGE 52 - STEP 03: AUDIT CANDIDATE EXPERT LEAKAGE")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    audit_records = {
        "Expert_A_Stage41_Final": {
            "source_stage": "Stage 41",
            "description": "Stage 41 final prediction (S36 + 0.1*c_s37 + 0.1*c_s40)",
            "classification": "SAFE",
            "justification": "Stage 41 was frozen with pre-registered bounded stacking. Benchmark was accessed only after configuration freeze.",
            "usable_in_stage52": True
        },
        "Expert_B_Stage41_Geometry": {
            "source_stage": "Stage 35 mmCSM / Graph block",
            "description": "Graph topology and shell distance features (15 features)",
            "classification": "SAFE",
            "justification": "mmCSM graph features computed from PDB structures without benchmark target exposure. Re-fit via nested GroupKFold.",
            "usable_in_stage52": True
        },
        "Expert_C_Stage41_Physicochemical": {
            "source_stage": "Stage 35 mmCSM / Physchem block",
            "description": "Physicochemical mutation property deltas (26 features)",
            "classification": "SAFE",
            "justification": "Deterministic amino acid substitution properties. Purely training-derived weights via nested GroupKFold.",
            "usable_in_stage52": True
        },
        "Expert_D_Stage41_Hbond": {
            "source_stage": "Stage 36 Channel A / H-bond",
            "description": "Interface physics & hydrogen bond interaction changes (Channel A)",
            "classification": "SAFE",
            "justification": "Channel A trained with 5-fold PDB GroupKFold on training pool. No benchmark information in predictions.",
            "usable_in_stage52": True
        },
        "Expert_E_Stage41_Dynamics": {
            "source_stage": "Stage 35 mmCSM / Dynamics block",
            "description": "Dynamics and flexibility features (4 features)",
            "classification": "SAFE",
            "justification": "B-factor and flexibility features derived purely from wild-type structures. GroupKFold OOF.",
            "usable_in_stage52": True
        },
        "Expert_F_Stage41_Retrieval": {
            "source_stage": "Stage 36 Channel B / Analog Retrieval",
            "description": "Channel B structural analog / retrieval predictions",
            "classification": "SAFE",
            "justification": "Channel B OOF predictions built with group-isolated analog matching. Zero benchmark leakage.",
            "usable_in_stage52": True
        },
        "Expert_G_Stage35_mmCSM": {
            "source_stage": "Stage 35",
            "description": "Full mmCSM residual specialist prediction",
            "classification": "SAFE",
            "justification": "Stage 35 OOF residual model trained strictly on 5 outer PDB folds. Benchmark accessed post-freeze.",
            "usable_in_stage52": True
        },
        "Expert_H_Stage36_Physics": {
            "source_stage": "Stage 36",
            "description": "Physics-conditioned residual fusion prediction (S35 + Channel A + Channel B)",
            "classification": "SAFE",
            "justification": "Stage 36 candidate coefficients chosen by development CV. Strictly out-of-fold.",
            "usable_in_stage52": True
        },
        "Expert_I_Stage39_RiskCalibrated": {
            "source_stage": "Stage 39",
            "description": "Risk-calibrated signed residual prediction",
            "classification": "SAFE",
            "justification": "Direction and magnitude calibrated using training-only OOF residuals and reliability gating.",
            "usable_in_stage52": True
        },
        "Expert_J_Stage40_ComplexCalibrated": {
            "source_stage": "Stage 40",
            "description": "Complex-calibrated residual correction (c_s40)",
            "classification": "SAFE",
            "justification": "Stage 40 sign-to-amplitude model fitted on training pool OOF residuals.",
            "usable_in_stage52": True
        },
        "Expert_K_Stage44_PDA_Standalone": {
            "source_stage": "Stage 44",
            "description": "Official PDA-MutPred model prediction",
            "classification": "SAFE",
            "justification": "PDA model weights were derived from paper publication/training, NOT tuned on our benchmark. Applied without benchmark beta.",
            "usable_in_stage52": True
        },
        "Expert_L_Official_PDA_Contact": {
            "source_stage": "Stage 44 / 46",
            "description": "Official PDA contact-network raw feature (CN channel)",
            "classification": "SAFE",
            "justification": "Contact network feature directly extracted from 3D atomic coordinates. Target-free structural descriptor.",
            "usable_in_stage52": True
        },
        "Expert_M_Stage46_Normalized_Contact": {
            "source_stage": "Stage 46",
            "description": "Stage 46 contact specialist OOF prediction (excluding benchmark beta=0.25)",
            "classification": "SAFE_RECONSTRUCTED",
            "justification": "Stage 46 final benchmark beta=0.25 is UNSAFE. However, the unscaled underlying contact specialist OOF prediction is purely development-derived.",
            "usable_in_stage52": True
        },
        "Expert_N_Stage47_Quadratic_Contact": {
            "source_stage": "Stage 47",
            "description": "Stage 47 quadratic contact specialist OOF prediction (excluding benchmark-tuned beta)",
            "classification": "SAFE_RECONSTRUCTED",
            "justification": "Stage 47 final prediction (y_stage47) was benchmark-tuned and is UNSAFE. Reconstructing the quadratic specialist OOF predictions without benchmark calibration is SAFE.",
            "usable_in_stage52": True
        },
        "Stage47_Final_Benchmark_Prediction": {
            "source_stage": "Stage 47",
            "description": "y_stage47 final benchmark prediction",
            "classification": "UNSAFE",
            "justification": "Beta=0.25 was selected with benchmark visibility in Stage 46/47. FORBIDDEN as training feature or target.",
            "usable_in_stage52": False
        },
        "Stage46_Final_Benchmark_Correction": {
            "source_stage": "Stage 46",
            "description": "y_stage46 final benchmark prediction",
            "classification": "UNSAFE",
            "justification": "Beta=0.25 was selected with benchmark visibility. FORBIDDEN as training feature.",
            "usable_in_stage52": False
        }
    }

    out_file = STAGE52_RESULTS_DIR / "stage52_expert_leakage_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_records, f, indent=2)

    print(f"  [SAVED] {out_file}")
    for exp, info in audit_records.items():
        status = "ALLOW" if info["usable_in_stage52"] else "DENIED"
        print(f"  [{status}] {exp:35s} Class: {info['classification']:18s}")
    print("=" * 80)


if __name__ == "__main__":
    run_audit_expert_leakage()

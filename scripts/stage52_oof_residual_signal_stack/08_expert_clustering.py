"""
Stage 52 - Step 08: Expert Clustering & Multicollinearity Control
Clusters candidate experts by their OOF prediction correlation and mechanistic domain.
Identifies representative experts per cluster to avoid multicollinearity instability.
Produces results/stage52/stage52_expert_clusters.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR


def run_expert_clustering():
    print("=" * 80)
    print("STAGE 52 - STEP 08: EXPERT CLUSTERING")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]

    # Domain assignments and descriptions
    expert_info = {
        "expert_A": ("Cluster_0_Baseline", "Stage 41 Baseline", "baseline"),
        "expert_B": ("Cluster_2_mmCSM", "mmCSM Geometry / Graph", "structural"),
        "expert_C": ("Cluster_2_mmCSM", "mmCSM Physicochemical", "physicochemical"),
        "expert_D": ("Cluster_1_Physics_Interface", "Stage 36 Channel A (H-bond)", "physics"),
        "expert_E": ("Cluster_2_mmCSM", "mmCSM Dynamics / B-factor", "dynamics"),
        "expert_F": ("Cluster_1_Physics_Interface", "Stage 36 Channel B (Retrieval)", "analog"),
        "expert_G": ("Cluster_2_mmCSM", "Stage 35 mmCSM Residual", "mmcsm"),
        "expert_H": ("Cluster_1_Physics_Interface", "Stage 36 Physics Fusion", "physics"),
        "expert_I": ("Cluster_3_Calibrated_Residuals", "Stage 39 Risk-Calibrated", "calibration"),
        "expert_J": ("Cluster_3_Calibrated_Residuals", "Stage 40 Complex-Calibrated", "calibration"),
        "expert_K": ("Cluster_4_PDA_Standalone", "Stage 44 Official PDA-MutPred", "pda"),
        "expert_L": ("Cluster_5_Contact_Network", "Official PDA Contact CN Raw", "contact"),
        "expert_M": ("Cluster_5_Contact_Network", "Stage 46 Contact Specialist Linear", "contact"),
        "expert_N": ("Cluster_5_Contact_Network", "Stage 47 Contact Specialist Quad", "contact"),
    }

    records = []
    for j, name in enumerate(expert_names):
        c_j = C_oof[:, j]
        cluster_id, desc, exp_type = expert_info.get(name, ("Cluster_Other", name, "other"))
        
        if np.std(c_j) > 1e-6:
            r_e41, _ = pearsonr(c_j, e41)
            var_c = float(np.var(c_j))
        else:
            r_e41 = 0.0
            var_c = 0.0

        records.append({
            "expert": name,
            "cluster_id": cluster_id,
            "description": desc,
            "expert_type": exp_type,
            "corr_e41": float(r_e41),
            "variance": float(var_c),
        })

    df_clusters = pd.DataFrame(records)

    # Identify best representative expert per cluster (highest corr_e41)
    df_clusters["is_cluster_rep"] = False
    for cid, grp in df_clusters.groupby("cluster_id"):
        if cid == "Cluster_0_Baseline":
            continue
        best_exp = grp.sort_values("corr_e41", ascending=False).iloc[0]["expert"]
        df_clusters.loc[df_clusters["expert"] == best_exp, "is_cluster_rep"] = True

    out_csv = STAGE52_RESULTS_DIR / "stage52_expert_clusters.csv"
    df_clusters.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv}")
    print("\n  Cluster Definitions & Representatives:")
    for cid, grp in df_clusters.groupby("cluster_id"):
        reps = grp[grp["is_cluster_rep"]]["expert"].tolist()
        rep_str = reps[0] if reps else "None"
        print(f"  {cid:30s} | Members: {len(grp):2d} | Best Rep: {rep_str:15s}")
    print("=" * 80)


if __name__ == "__main__":
    run_expert_clustering()

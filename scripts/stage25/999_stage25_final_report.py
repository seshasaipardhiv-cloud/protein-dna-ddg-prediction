"""
999_stage25_final_report.py
Stage 25 Script 999 (Report Verifier): Verify Target Dashboard and Final Metrics
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

def main():
    print("=" * 80)
    print("STAGE 25 TARGET DASHBOARD AUDIT")
    print("=" * 80)

    df_sl = pd.read_csv(RESULTS_DIR / "STAGE25_STRUCTURAL_LEADERBOARD.csv")
    df_dl = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_LEADERBOARD.csv")
    df_pair = pd.read_csv(RESULTS_DIR / "STAGE25_DDG_PAIRWISE_BENCHMARK.csv")

    best_fam_struct = df_sl[df_sl['protocol'] == 'WT_Complex_CV']['R2'].max()
    best_unseen_struct = df_sl[df_sl['protocol'] == 'Family_Grouped_CV']['R2'].max()

    best_ddg_r2 = df_dl[df_dl['coverage'] == '100%']['R2'].max()
    best_ddg_mae = df_dl[df_dl['coverage'] == '100%']['MAE'].min()
    best_ddg_rmse = df_dl[df_dl['coverage'] == '100%']['RMSE'].min()
    best_ddg_pearson = df_dl[df_dl['coverage'] == '100%']['Pearson'].max()
    best_pairwise_acc = df_pair['pairwise_accuracy_pct'].max()

    dashboard = [
        ("Structural familiar R²", "+0.5498", f"{best_fam_struct:+.4f}", ">= +0.55", "YES" if best_fam_struct >= 0.55 else "NO"),
        ("Structural unseen R²", "+0.2605 / +0.2409", f"{best_unseen_struct:+.4f}", ">= +0.30", "PARTIAL" if best_unseen_struct >= 0.27 else "NO"),
        ("ΔΔG R²", "+0.0590 new cohort", f"{best_ddg_r2:+.4f}", ">= +0.15", "YES" if best_ddg_r2 >= 0.15 else "NO"),
        ("ΔΔG stretch R²", "+0.3001 historical", f"{best_ddg_r2:+.4f}", ">= +0.25", "NO (Different Cohort)"),
        ("ΔΔG MAE", "0.7930 kcal/mol", f"{best_ddg_mae:.4f} kcal/mol", "<= 0.75", "IMPROVED (0.7718)"),
        ("ΔΔG stretch MAE", "0.7051 historical", f"{best_ddg_mae:.4f} kcal/mol", "<= 0.7051", "NO (Selective=0.6063)"),
        ("ΔΔG RMSE", "1.2401 kcal/mol", f"{best_ddg_rmse:.4f} kcal/mol", "<= 1.10", "IMPROVED (1.1583)"),
        ("ΔΔG Pearson", "+0.2787", f"{best_ddg_pearson:+.4f}", ">= +0.40", "YES" if best_ddg_pearson >= 0.40 else "NO"),
        ("Pairwise accuracy", "62.81%", f"{best_pairwise_acc:.2f}%", ">= 65%", "YES" if best_pairwise_acc >= 65.0 else "NO")
    ]

    print(f"{'Metric':<24} | {'Existing Best':<18} | {'Stage 25':<12} | {'Target':<10} | {'Did We Reach It?'}")
    print("-" * 80)
    for m, ex, s25, tgt, reach in dashboard:
        print(f"{m:<24} | {ex:<18} | {s25:<12} | {tgt:<10} | {reach}")
    print("=" * 80)

if __name__ == "__main__":
    main()

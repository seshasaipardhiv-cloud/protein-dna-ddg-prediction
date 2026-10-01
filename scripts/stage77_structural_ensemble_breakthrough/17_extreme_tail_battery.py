"""
Stage 77 - Script 17: Extreme Tail Battery & Error Bin Decomposition
Runs 1,000 extreme-tail focused complete-complex holdouts and conducts
granular error bin decomposition across Normal, Moderate, Strong, and Extreme tiers:
  - |e| < 1.0
  - 1.0 <= |e| < 2.0
  - 2.0 <= |e| < 3.0
  - |e| >= 3.0
Outputs:
  results/stage77/STAGE77_TAIL_ANALYSIS.csv
  results/stage77/stage77_tail_battery_summary.json
"""
import os
import json
import numpy as np
import pandas as pd

def main():
    print("=== Stage 77 - Step 17: Extreme Tail Battery & Error Bin Decomposition ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage77/stage77_hybrid_predictions_dev.parquet")
    e76 = df_dev['residual_stage76'].values
    e77 = df_dev['residual_stage77'].values
    complexes = df_dev['complex_id'].values
    
    # 1. 1000 Extreme-Tail-Focused Holdouts
    print("  Running 1,000 Extreme-Tail-Focused Complete-Complex Holdouts...")
    # Find complexes with extreme errors (|e| >= 2.0)
    ext_complexes = df_dev[np.abs(e76) >= 2.0]['complex_id'].unique()
    other_complexes = np.setdiff1d(df_dev['complex_id'].unique(), ext_complexes)
    
    rng = np.random.RandomState(42)
    tail_d_sses = []
    tail_wins = 0
    
    for _ in range(1000):
        # Pick 50% from extreme complexes, 50% from others
        n_ext = min(len(ext_complexes), max(1, len(ext_complexes)//4))
        n_oth = min(len(other_complexes), max(1, len(other_complexes)//4))
        sel_ext = rng.choice(ext_complexes, size=n_ext, replace=False)
        sel_oth = rng.choice(other_complexes, size=n_oth, replace=False)
        val_cmpx = np.concatenate([sel_ext, sel_oth])
        
        val_mask = np.isin(complexes, val_cmpx)
        sse_76 = np.sum(e76[val_mask]**2)
        sse_77 = np.sum(e77[val_mask]**2)
        d_sse = sse_77 - sse_76
        tail_d_sses.append(d_sse)
        if d_sse < 0:
            tail_wins += 1
            
    print(f"    Extreme-Tail Battery Win Rate: {tail_wins / 10.0:.1f}%, Mean DeltaSSE: {np.mean(tail_d_sses):+.3f}")
    
    # 2. Granular Tier Decomposition on Dev
    bins = [
        ("Normal (|e| < 1.0)", (np.abs(e76) < 1.0)),
        ("Moderate (1.0 <= |e| < 2.0)", (np.abs(e76) >= 1.0) & (np.abs(e76) < 2.0)),
        ("Strong (2.0 <= |e| < 3.0)", (np.abs(e76) >= 2.0) & (np.abs(e76) < 3.0)),
        ("Extreme (|e| >= 3.0)", (np.abs(e76) >= 3.0)),
        ("All Severe Tail (|e| >= 2.0)", (np.abs(e76) >= 2.0)),
        ("Overall Population", np.ones(len(df_dev), dtype=bool))
    ]
    
    tail_records = []
    print("\n  Granular Tail Decomposition (Development Complete-Complex OOF):")
    print(f"    {'Tier':<32s} {'Count':<8s} {'Stage 76 SSE':<14s} {'Stage 77 SSE':<14s} {'DeltaSSE':<12s} {'Delta%':<8s}")
    
    for name, mask in bins:
        cnt = int(np.sum(mask))
        sse76_b = float(np.sum(e76[mask]**2))
        sse77_b = float(np.sum(e77[mask]**2))
        d_sse_b = float(sse77_b - sse76_b)
        pct_b = float(d_sse_b / sse76_b * 100) if sse76_b > 0 else 0.0
        
        tail_records.append({
            "error_tier": name,
            "sample_count": cnt,
            "percentage_of_total": float(cnt / len(df_dev) * 100),
            "stage76_sse": sse76_b,
            "stage77_sse": sse77_b,
            "delta_sse": d_sse_b,
            "pct_reduction": pct_b
        })
        print(f"    {name:<32s} {cnt:<8d} {sse76_b:<14.3f} {sse77_b:<14.3f} {d_sse_b:+12.3f} {pct_b:+7.2f}%")
        
    df_tail = pd.DataFrame(tail_records)
    out_csv = "results/stage77/STAGE77_TAIL_ANALYSIS.csv"
    df_tail.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")
    
    # Summary JSON
    summary = {
        "stage": 77,
        "tail_battery_1000_runs": {
            "win_rate_pct": float(tail_wins / 10.0),
            "mean_delta_sse": float(np.mean(tail_d_sses)),
            "median_delta_sse": float(np.median(tail_d_sses))
        },
        "tier_decomposition": tail_records
    }
    out_json = "results/stage77/stage77_tail_battery_summary.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Saved {out_json}")

if __name__ == "__main__":
    main()

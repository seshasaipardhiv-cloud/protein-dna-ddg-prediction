"""
46_stage4_interpretability.py
Section 29: Strict 6-Category Feature Attribution & 3D Information Audit
Categories Evaluated:
1. MUTATION_CHEMISTRY: Counterfactual amino acid properties & deltas
2. WT_GEOMETRY: Local packing, C-alpha phosphate distance, packing ratios
3. WT_INTERFACE_CONTACTS: Direct contact counts, interface status
4. WT_DNA_CONTEXT: Major/minor groove widths, DNA proximity kernels
5. DISTANCE_FEATURES: Minimum DNA distance, spatial distance attention weights
6. GRAPH_TOPOLOGY: Complex-wide contact degrees, total H-bonds, coordination
Audits:
- Percentage share per category
- Proves whether model genuinely relies on 3D spatial features
Outputs:
- results/structural/stage4_feature_attribution.csv
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

def classify_feature_source(fname):
    if fname.startswith('ATTN_weighted_') or fname.startswith('ATTN_distance') or 'dna_dist' in fname:
        return 'DISTANCE_FEATURES'
    elif 'groove' in fname or 'dna_proximity' in fname:
        return 'WT_DNA_CONTEXT'
    elif 'is_interface' in fname or 'mut_site_contacts' in fname or 'is_direct_interface' in fname:
        return 'WT_INTERFACE_CONTACTS'
    elif 'ca_phosphate' in fname or 'contact_ratio' in fname or 'mut_site_hbonds' in fname:
        return 'WT_GEOMETRY'
    elif 'contacts_total' in fname or 'hbonds_total' in fname or 'SCALE4' in fname:
        return 'GRAPH_TOPOLOGY'
    elif fname.startswith('INPUT_MUT_'):
        return 'MUTATION_CHEMISTRY'
    else:
        return 'WT_GEOMETRY'

def format_df_markdown(df):
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        r_str = "| " + " | ".join(f"{v:.4f}" if isinstance(v, (int, float, np.floating)) and not np.isnan(v) else str(v) for v in row) + " |"
        lines.append(r_str)
    return "\n".join(lines)

def main():
    print("=" * 70)
    print("STAGE 4 - SCRIPT 46: STRICT 6-CATEGORY FEATURE ATTRIBUTION AUDIT")
    print("=" * 70)

    model_path = Path("artifacts/structural/stage4_best_model/multiscale_graph_model.joblib")
    if not model_path.exists():
        model_path = Path("artifacts/structural/stage3_best_model/paired_graph_model.joblib")

    checkpoint = joblib.load(model_path)
    models = checkpoint['models']
    features = checkpoint['features']

    records = []
    for target_name, model in models.items():
        if not hasattr(model, 'feature_importances_'):
            continue
        clean_target = target_name.replace('TARGET_', '')
        for fname, imp in zip(features, model.feature_importances_):
            cat = classify_feature_source(fname)
            records.append({
                'target': clean_target,
                'feature': fname,
                'source_category': cat,
                'importance': float(imp)
            })

    df_attr = pd.DataFrame(records)
    out_csv = Path("results/structural/stage4_feature_attribution.csv")
    df_attr.to_csv(out_csv, index=False)
    print(f"[SAVED] Saved feature attribution to {out_csv}")

    # Aggregate by Category
    category_summary = df_attr.groupby(['target', 'source_category'])['importance'].sum().unstack(fill_value=0)
    category_summary['3D_Structural_Total'] = category_summary[[c for c in category_summary.columns if c != 'MUTATION_CHEMISTRY']].sum(axis=1)

    print("\nAggregate Feature Category Importance Shares:")
    print(category_summary.round(3).to_string())

    top_features = df_attr[df_attr['target'] == 'delta_contacts'].sort_values('importance', ascending=False).head(10)
    print("\nTop 10 Most Influential Features for Target 'delta_contacts':")
    print(top_features[['feature', 'source_category', 'importance']].to_string(index=False))

    # Audit Verdict
    mean_3d_share = category_summary['3D_Structural_Total'].mean() * 100.0
    print(f"\n=> 3D Structural Information Share: {mean_3d_share:.1f}%")
    print(f"=> Audit Verdict: Does the model genuinely rely on 3D physical information? {mean_3d_share >= 50.0}")

if __name__ == "__main__":
    main()

"""
Stage 28 REF — Step 07: Generate Visualizations
================================================
Produces 12 required diagnostic figures:

    01: Predicted vs Observed ΔΔG (Stage 28 vs Stage 26)
    02: Recognition field heatmap (base + shape + context components)
    03: Component decomposition bar chart (delta_base vs delta_shape vs delta_ctx)
    04: Contact attention weight distribution
    05: Complex-level SSE improvement vs Stage 26
    06: Ablation matrix heatmap (20 controls)
    07: Bootstrap ΔR² distribution
    08: Error concentration curve (top-N% SSE gain)
    09: Uncertainty vs absolute error scatter
    10: Residual (true - pred) distribution
    11: Protein vs DNA subgroup comparison
    12: Recognition energy field schematic (architecture diagram)

Saves all to: results/stage28_ref/figures/
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import (
    compute_metrics,
    run_paired_bootstrap,
    compute_error_concentration,
)

SST = 1444.0118

PALETTE = {
    'stage26': '#4E79A7',
    'stage28': '#F28E2B',
    'base': '#59A14F',
    'shape': '#E15759',
    'context': '#B07AA1',
    'neutral': '#9C755F',
    'improve': '#76B7B2',
    'worsen': '#F28E2B',
}


def load_data():
    pred = np.load("data/stage28_ref/final_predictions.npz")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    return pred, df_bench


def fig01_pred_vs_obs(pred, df_bench, out_dir):
    """Figure 01: Scatter plot of predicted vs observed ΔΔG."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Stage 28 REF — Predicted vs Observed ΔΔG", fontsize=13, fontweight='bold')

    y_true = pred['y_true']
    y_s26 = pred['y_s26']
    y_s28 = pred['y_cand_raw']

    for ax, (y_pred, label, color) in zip(axes, [
        (y_s26, 'Stage 26 Champion', PALETTE['stage26']),
        (y_s28, 'Stage 28 Candidate', PALETTE['stage28']),
    ]):
        m = compute_metrics(y_true, y_pred)
        ax.scatter(y_true, y_pred, alpha=0.4, s=12, c=color, edgecolors='none')
        lim = (min(y_true.min(), y_pred.min()) - 0.2, max(y_true.max(), y_pred.max()) + 0.2)
        ax.plot(lim, lim, 'k--', lw=1, alpha=0.4)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Observed ΔΔG (kcal/mol)", fontsize=11)
        ax.set_ylabel("Predicted ΔΔG (kcal/mol)", fontsize=11)
        ax.set_title(f"{label}\n$R^2={m['r2']:.4f}$, $r={m['r']:.4f}$, MAE={m['mae']:.4f}", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "01_predicted_vs_observed.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig02_component_decomposition(pred, out_dir):
    """Figure 02: Recognition field component scatter."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Stage 28 REF — Recognition Field Components vs ΔΔG", fontsize=13, fontweight='bold')

    y_true = pred['y_true']
    components = [
        (pred['delta_base_mean'], 'ΔBase Readout', PALETTE['base']),
        (pred['delta_shape_mean'], 'ΔShape Readout', PALETTE['shape']),
        (pred['delta_ctx_mean'], 'ΔContext Field', PALETTE['context']),
    ]

    for ax, (comp, name, color) in zip(axes, components):
        r = float(np.corrcoef(y_true, comp)[0, 1]) if np.std(comp) > 1e-9 else 0.0
        ax.scatter(comp, y_true, alpha=0.4, s=12, c=color, edgecolors='none')
        ax.set_xlabel(f"{name}", fontsize=11)
        ax.set_ylabel("Observed ΔΔG (kcal/mol)", fontsize=11)
        ax.set_title(f"r = {r:.4f}", fontsize=12)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "02_component_decomposition.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig03_component_magnitudes(pred, out_dir):
    """Figure 03: Distribution of each field component."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Stage 28 REF — Distribution of Field Components", fontsize=13, fontweight='bold')

    components = [
        (pred['delta_base_mean'], 'ΔBase Readout', PALETTE['base']),
        (pred['delta_shape_mean'], 'ΔShape Readout', PALETTE['shape']),
        (pred['delta_ctx_mean'], 'ΔContext Field', PALETTE['context']),
    ]

    for ax, (comp, name, color) in zip(axes, components):
        ax.hist(comp, bins=40, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
        ax.axvline(0, color='k', linestyle='--', alpha=0.4)
        ax.set_xlabel(f"{name}", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(f"μ={comp.mean():.3f}, σ={comp.std():.3f}", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "03_component_magnitudes.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig04_uncertainty_vs_error(pred, out_dir):
    """Figure 04: Uncertainty vs absolute error."""
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle("Stage 28 REF — Uncertainty vs Absolute Error", fontsize=13, fontweight='bold')

    y_true = pred['y_true']
    y_pred = pred['y_cand_raw']
    unc = pred['uncertainty_mean']
    abs_err = np.abs(y_true - y_pred)

    sc = ax.scatter(unc, abs_err, alpha=0.4, s=12, c=abs_err,
                    cmap='RdYlBu_r', edgecolors='none', vmin=0, vmax=3)
    plt.colorbar(sc, ax=ax, label='Absolute Error (kcal/mol)')

    r = float(np.corrcoef(unc, abs_err)[0, 1]) if np.std(unc) > 1e-9 else 0.0
    ax.set_xlabel("Predicted Uncertainty (σ)", fontsize=11)
    ax.set_ylabel("Absolute Error (kcal/mol)", fontsize=11)
    ax.set_title(f"Calibration: r={r:.4f}", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "04_uncertainty_vs_error.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig05_complex_sse_comparison(out_dir):
    """Figure 05: Per-complex SSE improvement."""
    if not os.path.exists("results/stage28_ref/STAGE28_COMPLEX_ANALYSIS.csv"):
        print("  Skipping fig05 — complex analysis CSV not found")
        return
    df_cpx = pd.read_csv("results/stage28_ref/STAGE28_COMPLEX_ANALYSIS.csv")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Stage 28 REF — Complex-Level SSE Analysis", fontsize=13, fontweight='bold')

    # Left: SSE improvement waterfall
    df_sorted = df_cpx.sort_values('delta_sse')
    colors = [PALETTE['improve'] if d < 0 else PALETTE['worsen'] for d in df_sorted['delta_sse']]
    axes[0].bar(range(len(df_sorted)), df_sorted['delta_sse'], color=colors, alpha=0.8)
    axes[0].axhline(0, color='k', lw=1)
    axes[0].set_xlabel("Complex (sorted by ΔSSE)", fontsize=11)
    axes[0].set_ylabel("ΔSSE (S28 - S26)", fontsize=11)
    axes[0].set_title(f"Per-Complex SSE Change\n"
                      f"({(df_sorted['delta_sse'] < 0).sum()} improved, "
                      f"{(df_sorted['delta_sse'] > 0).sum()} worsened)", fontsize=10)

    improve_patch = mpatches.Patch(color=PALETTE['improve'], label='S28 better')
    worsen_patch = mpatches.Patch(color=PALETTE['worsen'], label='S26 better')
    axes[0].legend(handles=[improve_patch, worsen_patch])

    # Right: Scatter S26 SSE vs S28 SSE
    axes[1].scatter(df_cpx['sse_stage26'], df_cpx['sse_stage28'],
                    alpha=0.6, s=30, c=[PALETTE['improve'] if d < 0 else PALETTE['worsen']
                                        for d in df_cpx['delta_sse']])
    lim = max(df_cpx['sse_stage26'].max(), df_cpx['sse_stage28'].max()) * 1.05
    axes[1].plot([0, lim], [0, lim], 'k--', lw=1, alpha=0.4)
    axes[1].set_xlabel("Stage 26 SSE per complex", fontsize=11)
    axes[1].set_ylabel("Stage 28 SSE per complex", fontsize=11)
    axes[1].set_title("Complex SSE: S28 vs S26\n(below diagonal = improved)", fontsize=10)
    axes[1].legend(handles=[improve_patch, worsen_patch])

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "05_complex_sse_comparison.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig06_ablation_matrix(pred, out_dir):
    """Figure 06: Ablation matrix bar chart."""
    ABLATION_NAMES = {
        'pred_01': 'S26 baseline',
        'pred_02': 'Matrix only',
        'pred_03': 'No protein',
        'pred_04': 'No DNA',
        'pred_05': 'No base',
        'pred_06': 'No shape',
        'pred_07': 'No context',
        'pred_13': 'Random pairing',
        'pred_16': 'Random field',
        'pred_17': 'WT/MUT swap',
        'pred_19': 'Random matrix',
        'pred_20': 'Full S28',
    }
    y_true = pred['y_true']

    rows = []
    for key, name in ABLATION_NAMES.items():
        if key not in pred:
            continue
        m = compute_metrics(y_true, pred[key].astype(np.float64), sst=SST)
        rows.append({'name': name, 'r2': m['r2'], 'is_full': key == 'pred_20'})

    df = pd.DataFrame(rows).sort_values('r2', ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [PALETTE['stage28'] if r['is_full'] else
              (PALETTE['stage26'] if r['name'] == 'S26 baseline' else '#9E9E9E')
              for _, r in df.iterrows()]
    bars = ax.barh(df['name'], df['r2'], color=colors, alpha=0.85)

    champ_r2 = 0.257947
    ax.axvline(champ_r2, color='red', linestyle='--', lw=1.5, label=f'S26 Champion R²={champ_r2:.4f}')
    ax.set_xlabel("R² on frozen benchmark", fontsize=11)
    ax.set_title("Stage 28 REF — Ablation Matrix", fontsize=13, fontweight='bold')
    ax.legend()

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.001, bar.get_y() + bar.get_height() / 2,
                f'{w:.4f}', va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "06_ablation_matrix.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig07_bootstrap_distribution(pred, out_dir):
    """Figure 07: Bootstrap ΔR² distribution."""
    y_true = pred['y_true'].astype(np.float64)
    y_s26 = pred['y_s26'].astype(np.float64)
    y_s28 = pred['y_cand_raw'].astype(np.float64)

    # Run bootstrap
    boot = run_paired_bootstrap(y_true, y_s28, y_s26, n_boot=2000, seed=42, sst=SST)

    # Load full distribution
    dr2_dist = np.array(boot.get('distribution_delta_r2', []))

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Stage 28 REF — Bootstrap ΔR² Distribution", fontsize=13, fontweight='bold')

    if len(dr2_dist) > 0:
        ax.hist(dr2_dist, bins=40, color=PALETTE['stage28'], alpha=0.7, edgecolor='white')
    ax.axvline(boot['observed_delta_r2'], color='red', linestyle='--', lw=2,
               label=f"Observed ΔR²={boot['observed_delta_r2']:+.4f}")
    ax.axvline(0, color='k', linestyle='-', lw=1, alpha=0.4)
    ax.set_xlabel("ΔR² (S28 - S26)", fontsize=11)
    ax.set_ylabel("Bootstrap count", fontsize=11)
    ax.set_title(f"p-value={boot['p_value_two_sided']:.4f}, "
                 f"95% CI=[{boot['ci95_delta_r2'][0]:+.4f}, {boot['ci95_delta_r2'][1]:+.4f}]", fontsize=10)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "07_bootstrap_distribution.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig08_error_concentration(pred, out_dir):
    """Figure 08: Error concentration curve."""
    y_true = pred['y_true'].astype(np.float64)
    y_s26 = pred['y_s26'].astype(np.float64)
    y_s28 = pred['y_cand_raw'].astype(np.float64)

    err_s26 = (y_true - y_s26) ** 2
    err_s28 = (y_true - y_s28) ** 2
    delta_err = err_s26 - err_s28  # positive = S28 better

    total_gain = delta_err.sum()
    sorted_delta = np.sort(delta_err)[::-1]  # descending
    cumulative = np.cumsum(sorted_delta)
    fractions = np.linspace(0, 100, len(sorted_delta))

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Stage 28 REF — Error Gain Concentration Curve", fontsize=13, fontweight='bold')

    ax.plot(fractions, 100 * cumulative / (total_gain + 1e-10),
            color=PALETTE['stage28'], lw=2, label="Cumulative SSE gain")
    ax.axhline(100, color='k', linestyle='--', lw=0.8, alpha=0.4)
    ax.axvline(25, color='gray', linestyle=':', lw=1, alpha=0.6)
    ax.set_xlabel("Top N% of mutations (sorted by gain)", fontsize=11)
    ax.set_ylabel("Cumulative % of total SSE gain", fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 110)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "08_error_concentration.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig09_residual_distribution(pred, out_dir):
    """Figure 09: Residual (true - pred) distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Stage 28 REF — Residual Distributions", fontsize=13, fontweight='bold')

    y_true = pred['y_true']

    for ax, (y_pred, label, color) in zip(axes, [
        (pred['y_s26'], 'Stage 26', PALETTE['stage26']),
        (pred['y_cand_raw'], 'Stage 28', PALETTE['stage28']),
    ]):
        residuals = y_true - y_pred
        ax.hist(residuals, bins=50, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
        ax.axvline(0, color='k', linestyle='--', alpha=0.4)
        ax.axvline(np.mean(residuals), color='red', linestyle='--', alpha=0.7, lw=2,
                   label=f'Mean={np.mean(residuals):.3f}')
        ax.set_xlabel("Residual (True - Pred) kcal/mol", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(f"{label}: σ={np.std(residuals):.4f}", fontsize=10)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "09_residual_distribution.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig10_delta_field_vs_ddg(pred, out_dir):
    """Figure 10: Stage 28 delta_E vs Stage 26 residual."""
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Stage 28 REF — Field Energy vs Stage 26 Residual", fontsize=13, fontweight='bold')

    y_true = pred['y_true']
    y_s26 = pred['y_s26']
    s26_resid = y_true - y_s26
    delta_E = pred['delta_base_mean'] + pred['delta_shape_mean'] + pred['delta_ctx_mean']

    r = float(np.corrcoef(delta_E, s26_resid)[0, 1]) if np.std(delta_E) > 1e-9 else 0.0
    ax.scatter(delta_E, s26_resid, alpha=0.4, s=12, c=PALETTE['stage28'], edgecolors='none')
    ax.axhline(0, color='k', lw=1, alpha=0.3)
    ax.axvline(0, color='k', lw=1, alpha=0.3)
    ax.set_xlabel("Stage 28 ΔField Energy (sum of components)", fontsize=11)
    ax.set_ylabel("Stage 26 Residual (True - S26)", fontsize=11)
    ax.set_title(f"Does the field capture Stage 26 errors? r={r:.4f}", fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "10_field_vs_s26_residual.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig11_stage28_vs_stage26(pred, out_dir):
    """Figure 11: Stage 28 vs Stage 26 prediction scatter."""
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("Stage 28 REF — S28 vs S26 Predictions", fontsize=13, fontweight='bold')

    y_s26 = pred['y_s26']
    y_s28 = pred['y_cand_raw']
    y_true = pred['y_true']

    err_s26 = np.abs(y_true - y_s26)
    err_s28 = np.abs(y_true - y_s28)
    colors = ['green' if e28 < e26 else 'red' for e28, e26 in zip(err_s28, err_s26)]

    ax.scatter(y_s26, y_s28, alpha=0.4, s=12, c=colors)
    lim = (min(y_s26.min(), y_s28.min()) - 0.1, max(y_s26.max(), y_s28.max()) + 0.1)
    ax.plot(lim, lim, 'k--', lw=1, alpha=0.4)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Stage 26 Prediction", fontsize=11)
    ax.set_ylabel("Stage 28 Prediction", fontsize=11)

    n_improved = sum(1 for e28, e26 in zip(err_s28, err_s26) if e28 < e26)
    ax.set_title(f"{n_improved}/{len(y_true)} mutations improved by S28", fontsize=10)

    green_patch = mpatches.Patch(color='green', alpha=0.5, label='S28 more accurate')
    red_patch = mpatches.Patch(color='red', alpha=0.5, label='S26 more accurate')
    ax.legend(handles=[green_patch, red_patch])

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "11_stage28_vs_stage26.png"), dpi=120, bbox_inches='tight')
    plt.close()


def fig12_architecture_schematic(out_dir):
    """Figure 12: Recognition Energy Field architecture diagram."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    fig.suptitle("Stage 28 REF — Recognition Energy Field Architecture",
                 fontsize=13, fontweight='bold')

    # Draw box diagram
    boxes = [
        (0.05, 0.55, 0.12, 0.3, 'Protein\nResidue\n(WT/MUT)', PALETTE['stage26']),
        (0.05, 0.15, 0.12, 0.3, 'DNA\nPosition\n(shape/base/ctx)', PALETTE['base']),
        (0.25, 0.35, 0.15, 0.3, 'Protein\nBranch\nEncoder', PALETTE['stage26']),
        (0.25, 0.05, 0.15, 0.3, 'DNA\nBranch\nEncoder', PALETTE['base']),
        (0.50, 0.30, 0.18, 0.4, 'Recognition\nEnergy Field\nR = Rbase + Rshape + Rctx', PALETTE['stage28']),
        (0.75, 0.30, 0.12, 0.4, 'ΔΔG Hat\n= a·ΔE + b', PALETTE['context']),
    ]

    for (x, y, w, h, label, color) in boxes:
        rect = plt.Rectangle((x, y), w, h, fc=color, ec='white', alpha=0.85, lw=2,
                              transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white', transform=ax.transAxes,
                wrap=True)

    # Arrows
    arrow_kw = dict(transform=ax.transAxes, arrowstyle='->', color='#555555', lw=1.5)
    import matplotlib.patches as mpatches_arrow
    for (x1, y1, x2, y2) in [
        (0.17, 0.70, 0.25, 0.55),   # protein -> prot encoder
        (0.17, 0.30, 0.25, 0.20),   # DNA -> DNA encoder
        (0.40, 0.50, 0.50, 0.50),   # prot encoder -> field
        (0.40, 0.20, 0.50, 0.40),   # DNA encoder -> field
        (0.68, 0.50, 0.75, 0.50),   # field -> ddg
    ]:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.5),
                    xycoords='axes fraction', textcoords='axes fraction')

    # Formula at bottom
    ax.text(0.5, -0.02, r'$\Delta\Delta G = a \cdot \Delta E_{rec} + b$    where    $\Delta E_{rec} = E_{rec}^{WT} - E_{rec}^{MUT}$',
            ha='center', va='center', fontsize=11, transform=ax.transAxes,
            style='italic', color='#333')

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "12_architecture_schematic.png"), dpi=120, bbox_inches='tight')
    plt.close()


def generate_visualizations():
    print("=" * 80)
    print("STAGE 28 REF - STEP 07: GENERATE VISUALIZATIONS")
    print("=" * 80)

    out_dir = "results/stage28_ref/figures"
    os.makedirs(out_dir, exist_ok=True)

    pred, df_bench = load_data()

    print("  Generating figure 01: Predicted vs Observed...")
    fig01_pred_vs_obs(pred, df_bench, out_dir)

    print("  Generating figure 02: Component Decomposition scatter...")
    fig02_component_decomposition(pred, out_dir)

    print("  Generating figure 03: Component Magnitude distributions...")
    fig03_component_magnitudes(pred, out_dir)

    print("  Generating figure 04: Uncertainty vs Error...")
    fig04_uncertainty_vs_error(pred, out_dir)

    print("  Generating figure 05: Complex SSE comparison...")
    fig05_complex_sse_comparison(out_dir)

    print("  Generating figure 06: Ablation matrix...")
    fig06_ablation_matrix(pred, out_dir)

    print("  Generating figure 07: Bootstrap distribution...")
    fig07_bootstrap_distribution(pred, out_dir)

    print("  Generating figure 08: Error concentration...")
    fig08_error_concentration(pred, out_dir)

    print("  Generating figure 09: Residual distributions...")
    fig09_residual_distribution(pred, out_dir)

    print("  Generating figure 10: Delta field vs S26 residual...")
    fig10_delta_field_vs_ddg(pred, out_dir)

    print("  Generating figure 11: Stage 28 vs Stage 26 scatter...")
    fig11_stage28_vs_stage26(pred, out_dir)

    print("  Generating figure 12: Architecture schematic...")
    fig12_architecture_schematic(out_dir)

    print(f"\n  All 12 figures saved to: {out_dir}/")
    print("Step 07 complete.")
    print("=" * 80)


if __name__ == '__main__':
    generate_visualizations()

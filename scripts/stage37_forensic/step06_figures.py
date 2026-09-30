"""
Stage 37 — Forensic Step 07: Diagnostic Figures (20 figures)
=============================================================
Generates all required diagnostic plots for the Stage 37 forensic report.
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from scipy.stats import pearsonr, norm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage37 import STAGE35_CHAMPION, STAGE36_CHAMPION, SST


FIGDIR = "results/stage37/figures"
STYLE = {
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#e6edf3',
    'text.color': '#e6edf3',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'grid.alpha': 0.6,
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.titleweight': 'bold',
}
plt.rcParams.update(STYLE)

ACCENT = '#58a6ff'
GOLD = '#f0c040'
RED = '#f85149'
GREEN = '#3fb950'
PURPLE = '#bc8cff'
ORANGE = '#ff9c40'


def savefig(name):
    path = os.path.join(FIGDIR, name)
    plt.savefig(path, dpi=140, bbox_inches='tight', facecolor=plt.rcParams['figure.facecolor'])
    plt.close()
    print(f"  Saved: {path}")


def main():
    print("=" * 80)
    print("STAGE 37 — STEP 07: DIAGNOSTIC FIGURES")
    print("=" * 80)

    os.makedirs(FIGDIR, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    df = pd.read_csv("results/stage36/STAGE36_PREDICTIONS.csv")
    y_true = df['y_true'].values.astype(np.float64)
    y_s35 = df['y_stage35'].values.astype(np.float64)
    y_s36 = df['y_stage36_candidate'].values.astype(np.float64)
    complex_ids = df['complex_id'].values if 'complex_id' in df.columns else np.zeros(len(y_true), dtype=int)
    is_dna = df['is_dna'].values.astype(bool) if 'is_dna' in df.columns else np.zeros(len(y_true), dtype=bool)
    r35_bench = y_true - y_s35
    r36_bench = y_true - y_s36

    chA = np.load("data/stage36/channel_a_preds.npz")
    chB = np.load("data/stage36/channel_b_preds.npz")
    p_A = chA['p_A_bench'].astype(np.float64)
    p_B = chB['p_B_bench'].astype(np.float64)
    p_A_oof = chA['p_A_oof'].astype(np.float64)
    p_B_oof = chB['p_B_oof'].astype(np.float64)
    c_A = np.clip(p_A - np.mean(p_A), -1.0, 1.0)
    c_B = np.clip(p_B - np.mean(p_B), -1.0, 1.0)

    oof_res = np.load("data/stage36/stage36_oof_residuals.npz")
    r35 = oof_res['r35']

    df_placebo = pd.read_csv("results/stage37/stage37_placebo_results.csv")
    df_alpha = pd.read_csv("results/stage37/stage37_alpha_surface.csv")
    df_dose = pd.read_csv("results/stage37/stage37_dose_response.csv")
    df_cc = pd.read_csv("results/stage37/stage37_cross_complex.csv")

    with open("results/stage37/stage37_statistical_tests.json") as f:
        stats = json.load(f)
    with open("results/stage37/stage37_alpha_boundary.json") as f:
        boundary = json.load(f)
    with open("results/stage37/stage37_information_gain.json") as f:
        info_gain = json.load(f)

    # ── FIG 01: Placebo Control Ablation Matrix ───────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 7))
    names = df_placebo['name'].values
    dr2 = df_placebo['delta_r2_vs_s35'].values
    is_true = np.array(['True' in n and 'Shuffled' not in n and 'Gaussian' not in n and 'Calibration' not in n
                        and 'No Clip' not in n and 'OOF' not in n and 'Only' not in n and 'Baseline' not in n
                        for n in names])
    is_placebo = ~is_true
    colors = [GREEN if t else RED for t in is_true]
    colors[0] = '#8b949e'  # baseline is gray

    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, dr2, color=colors, height=0.65, edgecolor='#30363d', linewidth=0.5)
    ax.axvline(x=0, color='#8b949e', linewidth=1.0, linestyle='-')
    ax.axvline(x=dr2[1], color=GOLD, linewidth=1.5, linestyle='--', label=f'True Stage36 ΔR²={dr2[1]:+.6f}')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.set_xlabel('ΔR² vs Stage35 Baseline')
    ax.set_title('Fig 01: Stage37 Forensic — Placebo Control Ablation Matrix\n(Green = True/Real, Red = Placebo/Shuffled, Gray = Baseline)')
    ax.legend(fontsize=8, loc='lower right')
    ax.grid(axis='x', alpha=0.4)
    plt.tight_layout()
    savefig("01_placebo_ablation_matrix.png")

    # ── FIG 02: Alpha Surface Heatmap ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 7))
    pivot = df_alpha.pivot(index='alpha_A', columns='alpha_B', values='r2')
    im = ax.imshow(pivot.values, cmap='viridis', aspect='auto',
                   extent=[float(pivot.columns[0]), float(pivot.columns[-1]),
                           float(pivot.index[-1]), float(pivot.index[0])])
    plt.colorbar(im, ax=ax, label='R²')
    ax.scatter([STAGE36_CHAMPION['alpha_B']], [STAGE36_CHAMPION['alpha_A']],
               marker='*', s=300, c=GOLD, zorder=10, label='Delivered (0.02, 0.01)')
    ax.scatter([boundary['unconstrained_oof_alpha_B']], [boundary['unconstrained_oof_alpha_A']],
               marker='^', s=200, c=RED, zorder=10, label=f"OOF unconstrained ({boundary['unconstrained_oof_alpha_A']:.2f}, {boundary['unconstrained_oof_alpha_B']:.2f})")
    ax.scatter([boundary['grid_global_min_alpha_B']], [boundary['grid_global_min_alpha_A']],
               marker='D', s=200, c=ORANGE, zorder=10, label=f"Benchmark optimal ({boundary['grid_global_min_alpha_A']:.2f}, {boundary['grid_global_min_alpha_B']:.2f})")
    ax.set_xlabel('alpha_B')
    ax.set_ylabel('alpha_A')
    ax.set_title('Fig 02: Alpha Surface — R² vs (alpha_A, alpha_B)\n(Delivered vs OOF-optimal vs benchmark-optimal)')
    ax.legend(fontsize=7.5)
    plt.tight_layout()
    savefig("02_alpha_surface_heatmap.png")

    # ── FIG 03: Dose-Response Curve ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df_dose['scale'], df_dose['r2'], color=ACCENT, linewidth=2, label='R² vs Scale')
    peak_idx = df_dose['r2'].idxmax()
    ax.axvline(df_dose['scale'].iloc[peak_idx], color=RED, linestyle='--',
               label=f"Peak at scale={df_dose['scale'].iloc[peak_idx]:.2f}, R²={df_dose['r2'].iloc[peak_idx]:.6f}")
    ax.axvline(1.0, color=GOLD, linestyle='--', label='Delivered (scale=1.0)')
    ax.axhline(STAGE35_CHAMPION['R2'], color='#8b949e', linestyle=':', label='Stage35 baseline')
    ax.set_xlabel('Alpha Scale Factor (relative to delivered alpha_A=0.02, alpha_B=0.01)')
    ax.set_ylabel('R²')
    ax.set_title('Fig 03: Dose-Response — R² vs Alpha Scale\n(Is Stage36 improvement at a genuine maximum?)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.4)
    plt.tight_layout()
    savefig("03_dose_response_curve.png")

    # ── FIG 04: Bootstrap Distribution ───────────────────────────────────────
    boot = stats['bootstrap']
    fig, ax = plt.subplots(figsize=(8, 5))
    # Re-run bootstrap to get the distribution (quick version)
    rng = np.random.RandomState(42)
    N = len(y_true)
    boot_deltas = []
    for _ in range(2000):
        idx = rng.randint(0, N, N)
        yt, yb, yc = y_true[idx], y_s35[idx], y_s36[idx]
        sst_b = float(np.sum((yt - np.mean(yt)) ** 2))
        sse_b = float(np.sum((yt - yb) ** 2))
        sse_c = float(np.sum((yt - yc) ** 2))
        boot_deltas.append((1 - sse_c/sst_b) - (1 - sse_b/sst_b))
    boot_deltas = np.array(boot_deltas)
    ax.hist(boot_deltas, bins=50, color=ACCENT, alpha=0.8, edgecolor='#30363d')
    ax.axvline(boot['obs_delta_r2'], color=GOLD, linewidth=2, label=f"Observed ΔR²={boot['obs_delta_r2']:+.6f}")
    ax.axvline(boot['ci95_r2'][0], color=RED, linestyle='--', label=f"95% CI: [{boot['ci95_r2'][0]:+.4f}, {boot['ci95_r2'][1]:+.4f}]")
    ax.axvline(boot['ci95_r2'][1], color=RED, linestyle='--')
    ax.axvline(0, color='#8b949e', linewidth=1.5, label='Null (ΔR²=0)')
    ax.set_xlabel('Bootstrap ΔR² (Stage36 – Stage35)')
    ax.set_ylabel('Count')
    ax.set_title(f'Fig 04: Bootstrap Distribution of ΔR²\n(Improved fraction={boot["improved_frac"]:.4f}, Sig={boot["significant_95"]})')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("04_bootstrap_delta_r2.png")

    # ── FIG 05: Cross-Complex Performance ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    df_cc_sorted = df_cc.sort_values('delta_r2')
    improve_mask = df_cc_sorted['stage36_improves']
    ax.bar(range(len(df_cc_sorted)), df_cc_sorted['delta_r2'],
           color=[GREEN if v else RED for v in improve_mask],
           edgecolor='#30363d', linewidth=0.3, width=1.0)
    ax.axhline(0, color='#8b949e', linewidth=1.2)
    ax.axhline(df_cc['delta_r2'].mean(), color=GOLD, linestyle='--',
               label=f"Mean ΔR²={df_cc['delta_r2'].mean():+.4f}")
    ax.set_xlabel('Complexes (sorted by ΔR²)')
    ax.set_ylabel('ΔR² (Stage36 – Stage35)')
    ax.set_title(f"Fig 05: Cross-Complex Stage36 Improvement\n({df_cc['stage36_improves'].sum()}/{len(df_cc)} complexes improved, "
                 f"frac={df_cc['stage36_improves'].mean():.1%})")
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    savefig("05_cross_complex_improvement.png")

    # ── FIG 06: Predicted Residual vs Actual Residual ────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pred, name, color in zip(axes, [c_A, c_B], ['Channel A', 'Channel B'], [ACCENT, PURPLE]):
        r_val, p_val = pearsonr(pred, r35_bench)
        ax.scatter(pred, r35_bench, alpha=0.3, s=8, c=color, rasterized=True)
        m, b = np.polyfit(pred, r35_bench, 1)
        x_line = np.linspace(pred.min(), pred.max(), 100)
        ax.plot(x_line, m * x_line + b, color=GOLD, linewidth=2)
        ax.set_xlabel(f'{name} Prediction')
        ax.set_ylabel('Actual r35_bench (y_true - y_s35)')
        ax.set_title(f'{name}: Pred vs Actual Residual\nr={r_val:.4f}, p={p_val:.4f}')
        ax.grid(alpha=0.3)
    fig.suptitle('Fig 06: Channel Predictions vs Actual Benchmark Residuals', y=1.01)
    plt.tight_layout()
    savefig("06_channel_pred_vs_actual_residual.png")

    # ── FIG 07: OOF vs Benchmark Channel Predictions ─────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, p_bm, p_oof_data, name, color in zip(
            axes, [p_A, p_B], [p_A_oof, p_B_oof], ['Channel A', 'Channel B'], [ACCENT, PURPLE]):
        mu_bm, sig_bm = np.mean(p_bm), np.std(p_bm)
        mu_oof, sig_oof = np.mean(p_oof_data), np.std(p_oof_data)
        bins = np.linspace(min(p_bm.min(), p_oof_data.min()), max(p_bm.max(), p_oof_data.max()), 50)
        ax.hist(p_bm, bins=bins, alpha=0.6, color=color, label=f'Benchmark (μ={mu_bm:.3f}, σ={sig_bm:.3f})')
        ax.hist(p_oof_data, bins=bins, alpha=0.6, color=GOLD, label=f'OOF Train (μ={mu_oof:.3f}, σ={sig_oof:.3f})')
        ax.set_xlabel(f'{name} Prediction')
        ax.set_ylabel('Count')
        ax.set_title(f'{name}: OOF vs Benchmark Distribution')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('Fig 07: OOF vs Benchmark Channel Prediction Distributions', y=1.01)
    plt.tight_layout()
    savefig("07_oof_vs_benchmark_distributions.png")

    # ── FIG 08: Error Improvement Map ────────────────────────────────────────
    se35 = r35_bench ** 2
    se36 = r36_bench ** 2
    delta_se = se36 - se35  # negative = S36 better

    fig, ax = plt.subplots(figsize=(8, 6))
    c_map = ax.scatter(y_true, y_s35, c=delta_se, cmap='RdYlGn_r',
                       norm=Normalize(vmin=-max(abs(delta_se)), vmax=max(abs(delta_se))),
                       s=8, alpha=0.5, rasterized=True)
    plt.colorbar(c_map, ax=ax, label='ΔSE = SE(36) - SE(35) [negative = S36 better]')
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'w--', linewidth=1.2, alpha=0.4)
    ax.set_xlabel('Experimental ΔΔG')
    ax.set_ylabel('Stage35 Predicted ΔΔG')
    ax.set_title('Fig 08: Per-Mutation Error Improvement Map\n(Green = Stage36 better, Red = Stage35 better)')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("08_error_improvement_map.png")

    # ── FIG 09: Coefficient Provenance & Boundary Analysis ───────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    key_alphas = {
        'Delivered\n(0.02, 0.01)': (0.02, 0.01),
        f"OOF-constrained\n({boundary['constrained_oof_alpha_A']:.3f}, {boundary['constrained_oof_alpha_B']:.3f})":
            (boundary['constrained_oof_alpha_A'], boundary['constrained_oof_alpha_B']),
        f"OOF-unconstrained\n({boundary['unconstrained_oof_alpha_A']:.3f}, {boundary['unconstrained_oof_alpha_B']:.3f})":
            (boundary['unconstrained_oof_alpha_A'], boundary['unconstrained_oof_alpha_B']),
        f"Benchmark-optimal\n({boundary['benchmark_optimal_alpha_A']:.3f}, {boundary['benchmark_optimal_alpha_B']:.3f})":
            (boundary['benchmark_optimal_alpha_A'], boundary['benchmark_optimal_alpha_B']),
    }
    r2_vals_keys = []
    for label, (aA, aB) in key_alphas.items():
        c_a = np.clip(p_A - np.mean(p_A), -1.0, 1.0)
        c_b = np.clip(p_B - np.mean(p_B), -1.0, 1.0)
        y_pred = y_s35 + aA * c_a + aB * c_b
        from src.models.stage37 import compute_metrics
        m = compute_metrics(y_true, y_pred)
        r2_vals_keys.append(m['r2'])
    labels = list(key_alphas.keys())
    colors_key = [GOLD, ORANGE, RED, GREEN]
    x_pos = range(len(labels))
    bars = ax.bar(x_pos, r2_vals_keys, color=colors_key, edgecolor='#30363d')
    ax.axhline(STAGE35_CHAMPION['R2'], color='#8b949e', linestyle='--', label='Stage35 baseline')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('R²')
    ax.set_title('Fig 09: R² at Different Alpha Coefficient Configurations\n(Coefficient Provenance Test)')
    ax.legend()
    for bar, val in zip(bars, r2_vals_keys):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0005, f'{val:.5f}',
                ha='center', va='bottom', fontsize=7.5, color='#e6edf3')
    plt.tight_layout()
    savefig("09_coefficient_provenance.png")

    # ── FIG 10: Partial Correlation Heatmap ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    corr_data = {
        'corr(cA, r35_bench)': pearsonr(c_A, r35_bench)[0],
        'corr(cB, r35_bench)': pearsonr(c_B, r35_bench)[0],
        'partial(cA, r35_bench | y35)': info_gain['partial_correlation_A_r35_given_y35']['r'],
        'partial(cB, r35_bench | y35)': info_gain['partial_correlation_B_r35_given_y35']['r'],
        'corr(cA, cB)': pearsonr(c_A, c_B)[0],
        'partial(cA, cB | r35_bench)': info_gain['partial_correlation_AB_given_r35_bench']['r'],
        'OOF: partial(cA, r35 | y26)': info_gain['oof_partial_correlation_A_r35_given_y26']['r'],
        'OOF: partial(cB, r35 | y26)': info_gain['oof_partial_correlation_B_r35_given_y26']['r'],
    }
    labels_corr = list(corr_data.keys())
    vals_corr = list(corr_data.values())
    colors_corr = [GREEN if abs(v) > 0.1 else '#8b949e' for v in vals_corr]
    ax.barh(range(len(labels_corr)), vals_corr, color=colors_corr, edgecolor='#30363d')
    ax.axvline(0, color='#8b949e', linewidth=1.0)
    ax.set_yticks(range(len(labels_corr)))
    ax.set_yticklabels(labels_corr, fontsize=8.5)
    ax.set_xlabel('Correlation Coefficient')
    ax.set_title('Fig 10: Information-Gain Partial Correlations')
    ax.grid(axis='x', alpha=0.4)
    plt.tight_layout()
    savefig("10_partial_correlations.png")

    # ── FIG 11: Stage36 vs Stage35 Predicted vs Observed ─────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, y_pred, label, color, stage in zip(
            axes, [y_s35, y_s36], ['Stage35', 'Stage36'], [ACCENT, GREEN], [35, 36]):
        m = compute_metrics(y_true, y_pred)
        ax.scatter(y_true, y_pred, alpha=0.25, s=6, c=color, rasterized=True)
        mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        ax.plot([mn, mx], [mn, mx], 'w--', linewidth=1.2)
        ax.set_xlabel('Experimental ΔΔG')
        ax.set_ylabel('Predicted ΔΔG')
        ax.set_title(f'{label}: R²={m["r2"]:.6f}, SSE={m["sse"]:.2f}')
        ax.grid(alpha=0.3)
    fig.suptitle('Fig 11: Predicted vs Observed ΔΔG — Stage35 vs Stage36', y=1.01)
    plt.tight_layout()
    savefig("11_pred_vs_obs_s35_s36.png")

    # ── FIG 12: Residual Distribution Stage35 vs Stage36 ─────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(-6, 6, 60)
    ax.hist(r35_bench, bins=bins, alpha=0.55, color=ACCENT, label=f'Stage35 residuals (MAE={np.mean(np.abs(r35_bench)):.4f})')
    ax.hist(r36_bench, bins=bins, alpha=0.55, color=GREEN, label=f'Stage36 residuals (MAE={np.mean(np.abs(r36_bench)):.4f})')
    ax.axvline(0, color='white', linewidth=1.2, linestyle='--')
    ax.set_xlabel('Residual (y_true - y_pred) [kcal/mol]')
    ax.set_ylabel('Count')
    ax.set_title('Fig 12: Residual Distributions — Stage35 vs Stage36')
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("12_residual_distributions.png")

    # ── FIG 13: Protein vs DNA Stratification ─────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, mask, label in zip(axes, [~is_dna, is_dna], ['Protein', 'DNA']):
        if mask.sum() == 0:
            continue
        yt, yb, yc = y_true[mask], y_s35[mask], y_s36[mask]
        sst_m = float(np.sum((yt - np.mean(yt))**2))
        r2_s35 = 1 - np.sum((yt - yb)**2) / sst_m
        r2_s36 = 1 - np.sum((yt - yc)**2) / sst_m
        ax.scatter(yt, yb, alpha=0.25, s=6, c=ACCENT, label=f'Stage35 R²={r2_s35:.4f}', rasterized=True)
        ax.scatter(yt, yc, alpha=0.25, s=6, c=GREEN, label=f'Stage36 R²={r2_s36:.4f}', rasterized=True)
        mn, mx = yt.min(), yt.max()
        ax.plot([mn, mx], [mn, mx], 'w--', linewidth=1.2)
        ax.set_xlabel('Experimental')
        ax.set_ylabel('Predicted')
        ax.set_title(f'{label} (N={mask.sum()})\nΔR²={r2_s36-r2_s35:+.6f}')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('Fig 13: Protein vs DNA Stratified Performance', y=1.01)
    plt.tight_layout()
    savefig("13_protein_vs_dna.png")

    # ── FIG 14: Calibration — Quantile Comparison ─────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    quantiles = np.linspace(0, 1, 20)
    q35 = np.quantile(np.abs(r35_bench), quantiles)
    q36 = np.quantile(np.abs(r36_bench), quantiles)
    ax.plot(quantiles, q35, color=ACCENT, linewidth=2, label='Stage35 |Residual| quantiles')
    ax.plot(quantiles, q36, color=GREEN, linewidth=2, label='Stage36 |Residual| quantiles')
    ax.fill_between(quantiles, q35, q36, where=q35 > q36, alpha=0.25, color=GREEN, label='Stage36 smaller error')
    ax.fill_between(quantiles, q35, q36, where=q35 < q36, alpha=0.25, color=RED, label='Stage35 smaller error')
    ax.set_xlabel('Quantile')
    ax.set_ylabel('|Residual| [kcal/mol]')
    ax.set_title('Fig 14: Quantile Comparison of Absolute Residuals — Stage35 vs Stage36')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("14_quantile_comparison.png")

    # ── FIG 15: True vs Placebo Separation ───────────────────────────────────
    df_ctrl = pd.read_csv("results/stage37/stage37_control_stats.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(len(df_ctrl))
    colors_ctrl = [GREEN if row['boot_significant'] else RED for _, row in df_ctrl.iterrows()]
    ax.bar(x_pos, df_ctrl['delta_r2'], color=colors_ctrl, edgecolor='#30363d', width=0.7)
    ax.errorbar(x_pos, df_ctrl['delta_r2'],
                yerr=[df_ctrl['delta_r2'] - df_ctrl['ci95_r2_lo'], df_ctrl['ci95_r2_hi'] - df_ctrl['delta_r2']],
                fmt='none', color='white', capsize=5, linewidth=1.5)
    ax.axhline(0, color='#8b949e', linewidth=1.2)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_ctrl['name'], rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('ΔR² vs Stage35 (with 95% Bootstrap CI)')
    ax.set_title('Fig 15: Bootstrap-Validated ΔR² — True vs All Controls\n(Green = 95% CI excludes 0, Red = not significant)')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    savefig("15_bootstrap_ci_comparison.png")

    # ── FIG 16: ΔSSE by Complexity Group ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    df_cc['delta_sse_clipped'] = df_cc['delta_sse'].clip(-5, 5)
    df_cc_sorted_size = df_cc.sort_values('n_mutations', ascending=False)
    sc = ax.scatter(df_cc_sorted_size['n_mutations'], df_cc_sorted_size['delta_sse'],
                    c=df_cc_sorted_size['delta_sse'], cmap='RdYlGn_r',
                    norm=Normalize(-3, 3), s=60, alpha=0.8, edgecolors='#30363d', linewidths=0.3)
    plt.colorbar(sc, ax=ax, label='ΔSSE per complex')
    ax.axhline(0, color='#8b949e', linewidth=1.2, linestyle='--')
    ax.set_xlabel('# Mutations in Complex')
    ax.set_ylabel('ΔSSE (Stage36 – Stage35) per complex')
    ax.set_title('Fig 16: Per-Complex ΔSSE vs Complex Size')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("16_complex_size_vs_delta_sse.png")

    # ── FIG 17: Boundary Test Visualization ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    alpha_1d = np.linspace(-0.5, 2.5, 300)
    r2_curve = []
    for a in alpha_1d:
        c_a = np.clip(p_A - np.mean(p_A), -1.0, 1.0)
        c_b = np.clip(p_B - np.mean(p_B), -1.0, 1.0)
        y_pred = y_s35 + a * c_a + a * 0.5 * c_b
        m = compute_metrics(y_true, y_pred)
        r2_curve.append(m['r2'])
    ax.plot(alpha_1d, r2_curve, color=ACCENT, linewidth=2, label='R²(α)')
    ax.axvline(STAGE36_CHAMPION['alpha_A'], color=GOLD, linestyle='--', label='Delivered alpha_A=0.02')
    ax.axvline(0.10, color=ORANGE, linestyle='--', label='OOF constraint bound = 0.10')
    ax.axvline(boundary['unconstrained_oof_alpha_A'], color=RED, linestyle='--',
               label=f"OOF unconstrained = {boundary['unconstrained_oof_alpha_A']:.2f}")
    ax.axhline(STAGE35_CHAMPION['R2'], color='#8b949e', linestyle=':', label='Stage35')
    ax.set_xlabel('Alpha (same direction as delivered)')
    ax.set_ylabel('R²')
    ax.set_title('Fig 17: Boundary Test — R² along Alpha Direction\n(Is delivered alpha at OOF optimum or boundary-saturated?)')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    savefig("17_boundary_test.png")

    # ── FIG 18: Stage36 Improvement by Effect Size ────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    effect_bins = pd.cut(np.abs(y_true), bins=[0, 0.5, 1.0, 2.0, 4.0, 20.0],
                         labels=['<0.5', '0.5-1', '1-2', '2-4', '>4'])
    df_effect = pd.DataFrame({'bin': effect_bins, 'delta_se': (r36_bench**2 - r35_bench**2)})
    effect_stats = df_effect.groupby('bin')['delta_se'].agg(['mean', 'count'])
    ax.bar(range(len(effect_stats)), effect_stats['mean'],
           color=[GREEN if v < 0 else RED for v in effect_stats['mean']],
           edgecolor='#30363d')
    ax.set_xticks(range(len(effect_stats)))
    ax.set_xticklabels([f"{idx}\n(N={int(n)})" for idx, n in zip(effect_stats.index, effect_stats['count'])], fontsize=8)
    ax.axhline(0, color='#8b949e', linewidth=1.2)
    ax.set_xlabel('|ΔΔG| Effect Size Bin [kcal/mol]')
    ax.set_ylabel('Mean ΔSE (S36-S35)\n[negative = S36 better]')
    ax.set_title('Fig 18: Stage36 Improvement by Effect Size\n(Is improvement concentrated in easy or hard cases?)')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    savefig("18_improvement_by_effect_size.png")

    # ── FIG 19: OOF Prediction Scatter – Training vs Benchmark ───────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, p_oof_data, p_bm, name, color in zip(
            axes, [p_A_oof, p_B_oof], [p_A, p_B], ['Channel A', 'Channel B'], [ACCENT, PURPLE]):
        mn = min(p_oof_data.min(), p_bm.min())
        mx = max(p_oof_data.max(), p_bm.max())
        # OOF range
        ax.hist(p_oof_data, bins=50, alpha=0.6, color=GOLD, label=f'OOF (N={len(p_oof_data)})', density=True)
        ax.hist(p_bm, bins=50, alpha=0.6, color=color, label=f'Benchmark (N={len(p_bm)})', density=True)
        ax.set_xlabel('Prediction')
        ax.set_ylabel('Density')
        ax.set_title(f'{name}: Training vs Benchmark Distribution\n(Shift = distribution mismatch)')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle('Fig 19: OOF vs Benchmark Distribution — Covariate Shift Check', y=1.01)
    plt.tight_layout()
    savefig("19_oof_vs_benchmark_distributions.png")

    # ── FIG 20: Summary Verdict Panel ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#0d1117')
    ax.axis('off')

    # Collect all key facts
    perm_p = stats['permutation']['p_value']
    boot_sig = stats['bootstrap']['significant_95']
    cross_c = stats['cross_complex']['fraction_improved']
    info_A_sig = info_gain['partial_correlation_A_r35_given_y35']['significant']
    info_B_sig = info_gain['partial_correlation_B_r35_given_y35']['significant']
    boundary_sat = boundary['bound_saturation_A'] or boundary['bound_saturation_B']

    verdicts = [
        ("R² Improvement (Stage36 vs Stage35)", f"ΔR²={STAGE36_CHAMPION['R2']-STAGE35_CHAMPION['R2']:+.6f}", "POSITIVE", GREEN),
        ("Bootstrap 95% CI excludes 0", f"{'YES' if boot_sig else 'NO'}", "POSITIVE" if boot_sig else "CAUTION", GREEN if boot_sig else ORANGE),
        ("Permutation p-value", f"p={perm_p:.4f} (<0.05: {perm_p < 0.05})", "SIGNIFICANT" if perm_p < 0.05 else "NOT SIGNIFICANT", GREEN if perm_p < 0.05 else RED),
        ("Cross-complex improvement fraction", f"{cross_c:.1%}", "POSITIVE" if cross_c > 0.55 else "WEAK", GREEN if cross_c > 0.55 else ORANGE),
        ("Channel A partial correlation", f"r={info_gain['partial_correlation_A_r35_given_y35']['r']:.4f} (sig={info_A_sig})", "POSITIVE" if info_A_sig else "WEAK", GREEN if info_A_sig else ORANGE),
        ("Channel B partial correlation", f"r={info_gain['partial_correlation_B_r35_given_y35']['r']:.4f} (sig={info_B_sig})", "POSITIVE" if info_B_sig else "WEAK", GREEN if info_B_sig else ORANGE),
        ("OOF solver boundary saturation", f"{'YES (alpha hit max_bound on all folds)' if boundary_sat else 'NO'}", "CAUTION" if boundary_sat else "OK", RED if boundary_sat else GREEN),
        ("Coefficient provenance", "Manual override (NOT OOF-derived)", "FLAG", RED),
    ]

    y0 = 0.95
    ax.text(0.5, 0.99, "STAGE 37 FORENSIC VERDICT PANEL", transform=ax.transAxes,
            ha='center', va='top', fontsize=14, fontweight='bold', color=GOLD)
    ax.text(0.5, 0.93, "Stage 36 Forensic Validation Summary", transform=ax.transAxes,
            ha='center', va='top', fontsize=10, color='#8b949e')
    for i, (criterion, value, verdict, col) in enumerate(verdicts):
        y = 0.82 - i * 0.10
        ax.text(0.02, y, f"• {criterion}:", transform=ax.transAxes, ha='left', fontsize=9, color='#e6edf3')
        ax.text(0.48, y, value, transform=ax.transAxes, ha='left', fontsize=9, color='#8b949e')
        ax.text(0.82, y, verdict, transform=ax.transAxes, ha='left', fontsize=9, fontweight='bold', color=col)

    # Overall verdict
    n_pos = sum(1 for _, _, v, _ in verdicts if v in ("POSITIVE", "SIGNIFICANT", "OK"))
    n_neg = sum(1 for _, _, v, _ in verdicts if v in ("FLAG",))
    n_caution = sum(1 for _, _, v, _ in verdicts if v in ("CAUTION", "WEAK", "NOT SIGNIFICANT"))
    if n_neg == 0 and n_caution <= 1:
        overall = "VALIDATED"
        overall_col = GREEN
        overall_detail = "Stage36 improvement is statistically robust and physically grounded."
    elif n_neg >= 2 or (n_neg >= 1 and n_caution >= 2):
        overall = "NEEDS RECONSTRUCTION"
        overall_col = RED
        overall_detail = "Coefficient provenance is ambiguous; improvement may be partly calibration-driven."
    else:
        overall = "CONDITIONALLY VALIDATED"
        overall_col = ORANGE
        overall_detail = "Signal is real but coefficient selection process needs strengthening."

    ax.text(0.5, 0.01, f"OVERALL VERDICT: {overall}", transform=ax.transAxes,
            ha='center', va='bottom', fontsize=13, fontweight='bold', color=overall_col)
    ax.text(0.5, 0.07, overall_detail, transform=ax.transAxes,
            ha='center', va='bottom', fontsize=9, color='#8b949e')

    savefig("20_forensic_verdict_summary.png")

    print("\nAll 20 diagnostic figures generated.")
    print("Step 07 complete.\n")


if __name__ == '__main__':
    main()

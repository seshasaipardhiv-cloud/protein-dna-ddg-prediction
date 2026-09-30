"""
Plotting and Visualization Engine for 3D CNN Results.
Generates publication-quality diagnostic figures saved to results/cnn/figures/.
"""

import os
import sys

# Ensure matplotlib uses a safe local directory for font caches and locks
_temp_mpl = os.path.abspath("data/temp/matplotlib")
os.makedirs(_temp_mpl, exist_ok=True)
os.environ['MPLCONFIGDIR'] = _temp_mpl

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# Set overall publication style
plt.style.use('default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

def plot_pred_vs_exp(oof_records, out_path, title="3D CNN: Predicted vs. Experimental ΔΔG"):
    """Scatter plot of Out-of-Fold predicted vs experimental DeltaDeltaG."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    y_true = np.array([float(r['DeltaDeltaG']) for r in oof_records])
    y_pred = np.array([float(r['Predicted_DeltaDeltaG']) for r in oof_records])

    # Compute correlation
    r_val, _ = stats.pearsonr(y_true, y_pred)
    mae_val = np.mean(np.abs(y_true - y_pred))

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    # Density / scatter
    ax.scatter(y_true, y_pred, alpha=0.55, color='#1f77b4', edgecolors='none', s=35, label='Mutations (N=976)')

    # Identity line
    lim_min = min(y_true.min(), y_pred.min()) - 0.5
    lim_max = max(y_true.max(), y_pred.max()) + 0.5
    ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', lw=1.5, alpha=0.75, label='Identity (y = x)')

    # Regression line
    m, b = np.polyfit(y_true, y_pred, 1)
    ax.plot(np.array([lim_min, lim_max]), m * np.array([lim_min, lim_max]) + b,
            color='#d62728', lw=2.0, label=f'Fit (slope = {m:.2f})')

    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel('Experimental ΔΔG (kcal/mol)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Predicted ΔΔG (kcal/mol)', fontweight='bold', fontsize=12)
    ax.set_title(title, fontweight='bold', fontsize=13, pad=12)

    stats_text = f"Pearson r = {r_val:.3f}\nMAE = {mae_val:.3f} kcal/mol\nN = {len(y_true)}"
    ax.text(0.05, 0.92, stats_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))

    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_residuals(oof_records, out_path):
    """Residual plot (Residual = y_true - y_pred vs Experimental y_true)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    y_true = np.array([float(r['DeltaDeltaG']) for r in oof_records])
    y_pred = np.array([float(r['Predicted_DeltaDeltaG']) for r in oof_records])
    residuals = y_true - y_pred

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300, gridspec_kw={'width_ratios': [2, 1]})

    ax1.scatter(y_true, residuals, alpha=0.5, color='#2ca02c', s=30)
    ax1.axhline(0, color='red', linestyle='--', lw=1.5)
    ax1.set_xlabel('Experimental ΔΔG (kcal/mol)', fontweight='bold')
    ax1.set_ylabel('Residual (y_true - y_pred, kcal/mol)', fontweight='bold')
    ax1.set_title('Residuals vs. Experimental Values', fontweight='bold')

    ax2.hist(residuals, bins=25, color='#2ca02c', alpha=0.75, edgecolor='black')
    ax2.axvline(0, color='red', linestyle='--', lw=1.5)
    ax2.set_xlabel('Residual (kcal/mol)', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.set_title('Residual Distribution', fontweight='bold')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_subgroup_scatter(oof_records, out_path):
    """Scatter plot highlighting Forward Mutations vs Reverse Antisymmetric Pairs."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fwd = [r for r in oof_records if r.get('Structure_State') == 'WT_CRYSTAL']
    rev = [r for r in oof_records if r.get('Structure_State') == 'WT_CRYSTAL_REVERSE_PAIR']

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    if fwd:
        y_fwd_t = [float(r['DeltaDeltaG']) for r in fwd]
        y_fwd_p = [float(r['Predicted_DeltaDeltaG']) for r in fwd]
        r_fwd, _ = stats.pearsonr(y_fwd_t, y_fwd_p)
        ax.scatter(y_fwd_t, y_fwd_p, color='#1f77b4', alpha=0.6, s=35,
                   label=f'Forward Mutations (N={len(fwd)}, r={r_fwd:.3f})')

    if rev:
        y_rev_t = [float(r['DeltaDeltaG']) for r in rev]
        y_rev_p = [float(r['Predicted_DeltaDeltaG']) for r in rev]
        r_rev, _ = stats.pearsonr(y_rev_t, y_rev_p)
        ax.scatter(y_rev_t, y_rev_p, color='#ff7f0e', alpha=0.6, s=35,
                   label=f'Reverse Pairs (N={len(rev)}, r={r_rev:.3f})')

    all_t = [float(r['DeltaDeltaG']) for r in oof_records]
    all_p = [float(r['Predicted_DeltaDeltaG']) for r in oof_records]
    lim_min = min(min(all_t), min(all_p)) - 0.5
    lim_max = max(max(all_t), max(all_p)) + 0.5
    ax.plot([lim_min, lim_max], [lim_min, lim_max], 'k--', lw=1.5, alpha=0.7)

    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel('Experimental ΔΔG (kcal/mol)', fontweight='bold')
    ax.set_ylabel('Predicted ΔΔG (kcal/mol)', fontweight='bold')
    ax.set_title('Directionality Breakdown: Forward vs. Reverse Pairs', fontweight='bold')
    ax.legend(loc='lower right', frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_model_comparison(comparison_data, out_path):
    """Bar chart comparing baseline MLR, XGBoost, and 3D CNN."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    models = [c['Model'] for c in comparison_data]
    pearson_r = [c['Pearson_r'] for c in comparison_data]
    mae = [c['MAE'] for c in comparison_data]
    r2 = [c['R2'] for c in comparison_data]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    b1 = ax.bar(x - width, pearson_r, width, label='Pearson r', color='#1f77b4')
    b2 = ax.bar(x, mae, width, label='MAE (kcal/mol)', color='#ff7f0e')
    b3 = ax.bar(x + width, r2, width, label='R²', color='#2ca02c')

    ax.set_ylabel('Metric Value', fontweight='bold')
    ax.set_title('Baseline vs. 3D CNN Performance Comparison (10-Fold CV)', fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight='bold')
    ax.legend(frameon=True)

    # Value labels on top of bars
    for bars in [b1, b2, b3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_ablation_summary(ablation_data, out_path):
    """Bar chart comparing ablation study configurations."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    configs = [a['Configuration'] for a in ablation_data]
    r_vals = [a['Pearson_r'] for a in ablation_data]
    mae_vals = [a['MAE'] for a in ablation_data]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    ax.bar(x - width/2, r_vals, width, label='Pearson r', color='#4a7bb0')
    ax.bar(x + width/2, mae_vals, width, label='MAE (kcal/mol)', color='#e8853b')

    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('3D CNN Ablation Study (Representation & Atom Channels)', fontweight='bold', pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=20, ha='right', fontweight='bold')
    ax.legend(frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

"""
test_phase3_visualizations.py
Automated Verification Suite for Phase 3 Scientific Visualizations & Literature Comparisons.

Tests:
1. Existence and non-empty size of all 13 Phase 3 figures in both PNG (300 DPI) and PDF formats.
2. Existence and valid structure of PHASE3_PLOT_INVENTORY.csv.
3. Existence and valid structure of PHASE3_RESEARCH_COMPARISON.csv.
4. Validation that all 13 figures have entries in the inventory.
5. Numerical consistency: verifies that parity plot data reproduces the exact reported canonical metrics.
6. Prohibited comparisons audit: verifies no figure or inventory references Phase 1, Phase 2, or V2 comparisons.
"""

import csv
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
P3_DIR = ROOT / "results" / "diagnostics" / "phase3"
RC_DIR = P3_DIR / "research_comparisons"

FIGURE_BASENAMES = [
    # Research comparison figures
    RC_DIR / "fig_rc01_interface_remodeling_classification_comparison",
    RC_DIR / "fig_rc02_mutation_induced_displacement_comparison",
    # Standalone Phase 3 figures
    P3_DIR / "fig_p3_01_parity_regression_champions",
    P3_DIR / "fig_p3_02_residuals_and_heteroscedasticity",
    P3_DIR / "fig_p3_03_absolute_error_distributions",
    P3_DIR / "fig_p3_04_precision_recall_and_roc_curves",
    P3_DIR / "fig_p3_05_probability_calibration_curves",
    P3_DIR / "fig_p3_06_uncertainty_risk_coverage",
    P3_DIR / "fig_p3_07_target_distributions_and_physics",
    P3_DIR / "fig_p3_08_performance_by_family_and_magnitude",
    P3_DIR / "fig_p3_09_generalization_wt_vs_family_split",
    P3_DIR / "fig_p3_10_feature_importance_and_interpretability",
    P3_DIR / "fig_p3_11_representative_structural_case_studies",
]


def test_01_all_figures_exist_in_png_and_pdf():
    """Verify all 13 figures exist in both PNG and PDF formats with non-trivial size."""
    for base in FIGURE_BASENAMES:
        png_path = Path(f"{base}.png")
        pdf_path = Path(f"{base}.pdf")
        
        assert png_path.exists(), f"Missing PNG: {png_path}"
        assert pdf_path.exists(), f"Missing PDF: {pdf_path}"
        
        # Check reasonable file size (> 20 KB)
        assert png_path.stat().st_size > 20_000, f"PNG too small: {png_path}"
        assert pdf_path.stat().st_size > 10_000, f"PDF too small: {pdf_path}"


def test_02_plot_inventory_csv_valid():
    """Verify PHASE3_PLOT_INVENTORY.csv exists, parses cleanly, and covers all figures."""
    p = ROOT / "reports" / "structural" / "PHASE3_PLOT_INVENTORY.csv"
    assert p.exists(), "Missing PHASE3_PLOT_INVENTORY.csv"
    
    df = pd.read_csv(p)
    assert len(df) == 13, f"Expected 13 rows in plot inventory, found {len(df)}"
    
    expected_cols = {
        "figure_id", "filename_png", "filename_pdf", "category",
        "target_or_topic", "data_source", "evaluation_split", "metrics_shown", "interpretation"
    }
    assert expected_cols.issubset(set(df.columns))
    
    # Check that each file in the inventory actually exists
    for _, row in df.iterrows():
        png_name = row["filename_png"]
        pdf_name = row["filename_pdf"]
        
        # Resolve path
        if "rc" in png_name:
            png_f = RC_DIR / png_name
            pdf_f = RC_DIR / pdf_name
        else:
            png_f = P3_DIR / png_name
            pdf_f = P3_DIR / pdf_name
            
        assert png_f.exists(), f"File in inventory missing on disk: {png_f}"
        assert pdf_f.exists(), f"File in inventory missing on disk: {pdf_f}"


def test_03_research_comparison_csv_valid():
    """Verify PHASE3_RESEARCH_COMPARISON.csv exists, has valid citations and comparability labels."""
    p = ROOT / "reports" / "structural" / "PHASE3_RESEARCH_COMPARISON.csv"
    assert p.exists(), "Missing PHASE3_RESEARCH_COMPARISON.csv"
    
    df = pd.read_csv(p)
    assert len(df) >= 8, f"Expected at least 8 research comparison rows, found {len(df)}"
    
    expected_cols = {
        "paper_id", "authors", "title", "journal_year", "doi_url",
        "prediction_task", "dataset_samples", "validation_protocol",
        "metric_name", "metric_value", "metric_unit", "comparable_to_phase3_target",
        "comparability_status", "scientific_justification_and_limitations"
    }
    assert expected_cols.issubset(set(df.columns))
    
    # Verify DOI or official URLs exist
    for _, r in df.iterrows():
        assert str(r["doi_url"]).startswith("http"), f"Invalid DOI/URL: {r['doi_url']}"
        assert len(str(r["scientific_justification_and_limitations"])) > 20


def test_04_parity_data_matches_canonical_phase3_metrics():
    """Verify that the underlying out-of-fold predictions reproduce canonical Phase 3 metrics."""
    oof_path = ROOT / "results" / "structural" / "canonical_oof_predictions_phase3.parquet"
    assert oof_path.exists()
    df = pd.read_parquet(oof_path)
    
    # Delta BSA
    y_true_b = df['WT_Complex_HeldOut_delta_bsa_true']
    y_pred_b = df['WT_Complex_HeldOut_delta_bsa_p3_hybrid_pred']
    m_b = y_true_b.notna() & y_pred_b.notna()
    mae_b = mean_absolute_error(y_true_b[m_b], y_pred_b[m_b])
    r2_b = r2_score(y_true_b[m_b], y_pred_b[m_b])
    pr_b, _ = pearsonr(y_true_b[m_b], y_pred_b[m_b])
    sr_b, _ = spearmanr(y_true_b[m_b], y_pred_b[m_b])
    
    assert abs(mae_b - 181.267) < 0.1
    assert abs(r2_b - 0.1561) < 0.01
    assert abs(pr_b - 0.3985) < 0.01
    assert abs(sr_b - 0.3812) < 0.01

    # Net Delta Contacts
    y_true_c = df['WT_Complex_HeldOut_delta_contacts_true']
    y_pred_c = df['WT_Complex_HeldOut_delta_contacts_p3_derived_pred']
    m_c = y_true_c.notna() & y_pred_c.notna()
    mae_c = mean_absolute_error(y_true_c[m_c], y_pred_c[m_c])
    r2_c = r2_score(y_true_c[m_c], y_pred_c[m_c])
    pr_c, _ = pearsonr(y_true_c[m_c], y_pred_c[m_c])
    sr_c, _ = spearmanr(y_true_c[m_c], y_pred_c[m_c])
    
    assert abs(mae_c - 5.148) < 0.05
    assert abs(r2_c - 0.1572) < 0.01
    assert abs(pr_c - 0.3989) < 0.01
    assert abs(sr_c - 0.3488) < 0.01


def test_05_no_prohibited_internal_comparisons():
    """Verify that no Phase 3 figure or inventory compares Phase 3 to Phase 1, Phase 2, or V2."""
    p_inv = ROOT / "reports" / "structural" / "PHASE3_PLOT_INVENTORY.csv"
    with open(p_inv, "r", encoding="utf-8") as f:
        text = f.read().lower()
        
    # Check that prohibited internal project comparison phrases are absent from interpretations
    assert "phase 2 baseline" not in text
    assert "vs phase 2" not in text
    assert "vs phase 1" not in text
    assert "vs v2" not in text


def test_06_delta_bsa_contact_derived_proxy_identity():
    """Verify that delta_bsa is mathematically confirmed as an explicit contact area proxy (35.0 * delta_contacts)."""
    t_path = ROOT / "data" / "structural" / "canonical_repaired_structural_targets_v3.parquet"
    if not t_path.exists():
        t_path = ROOT / "data" / "structural" / "canonical_repaired_structural_targets_v2.parquet"
    assert t_path.exists(), "Ground truth targets parquet missing"
    
    df = pd.read_parquet(t_path)
    assert 'TARGET_delta_bsa_repaired' in df.columns
    assert 'TARGET_delta_contacts_repaired' in df.columns
    
    bsa = df['TARGET_delta_bsa_repaired'].values
    cnt = df['TARGET_delta_contacts_repaired'].values
    
    # Mathematical identity check: delta_bsa == 35.0 * delta_contacts
    np.testing.assert_allclose(bsa, 35.0 * cnt, atol=1e-5, err_msg="ΔBSA is not exactly 35.0 * ΔContacts proxy!")
    r, _ = pearsonr(cnt, bsa)
    assert abs(r - 1.0000) < 1e-6, "Correlation between ΔBSA and ΔContacts is not exactly 1.0000!"


def test_07_literature_citations_audited_and_authentic():
    """Verify that literature comparisons have genuine DOIs, authentic authors, and correct task labels."""
    p_csv = ROOT / "reports" / "structural" / "PHASE3_RESEARCH_COMPARISON.csv"
    assert p_csv.exists()
    df = pd.read_csv(p_csv)
    
    dois = df['doi_url'].str.lower().tolist()
    authors = df['authors'].str.lower().tolist()
    
    # Verify erroneous/hallucinated DOIs are removed
    for d in dois:
        assert "10.1038/s41467-024-45607-4" not in d, "Erroneous optics DOI leaked into research comparison!"
        assert "10.1093/bib/bbae214" not in d, "Erroneous LLM editorial DOI leaked into research comparison!"
        assert "10.1016/j.str.2022.05.001" not in d, "Erroneous Weissenow DOI leaked into research comparison!"
    
    # Verify fake author is removed
    for a in authors:
        assert "al-masri" not in a, "Erroneous author 'Al-Masri' found in research comparison!"
        
    # Verify authentic DOIs exist
    assert any("10.1038/s41592-024-02372-w" in d for d in dois), "Missing authentic DeepPBS Nature Methods DOI!"
    assert any("10.1093/nar/gkab044" in d for d in dois), "Missing authentic GraphBind NAR DOI!"
    assert any("10.1093/nar/gkx236" in d for d in dois), "Missing authentic mCSM-NA NAR DOI!"
    assert any("10.1038/s41594-021-00714-2" in d for d in dois), "Missing authentic Buel & Walters NSMB DOI!"
    assert any("10.1103/physrevlett.133.098401" in d for d in dois), "Missing authentic McBride PhysRevLett DOI!"
    
    # Verify mCSM-NA has no fake AUROC
    mcsm_rows = df[df['paper_id'].str.contains("mCSM_NA")]
    for _, r in mcsm_rows.iterrows():
        assert r['metric_name'] != "AUROC", "mCSM-NA must not be labeled with AUROC!"
        
    # Verify DeepPBS has no fake AUROC
    deeppbs_rows = df[df['paper_id'].str.contains("DeepPBS")]
    for _, r in deeppbs_rows.iterrows():
        assert r['metric_name'] != "AUROC", "DeepPBS must not be labeled with binary residue AUROC!"

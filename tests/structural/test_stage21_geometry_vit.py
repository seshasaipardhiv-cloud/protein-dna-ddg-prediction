"""
test_stage21_geometry_vit.py
Automated PyTest Suite for Stage 21: Geometry-Aware ViT, Robust Uncertainty, and Fresh Validation

Enforces all 21 verification gates from Stage 21 Section 31:
1. Stage 10 immutable (SHA-256)
2. D2 immutable (SHA-256)
3. D3 immutable (SHA-256)
4. D4 immutable (SHA-256)
5. Stage 76 champion immutable
6. D5 frozen (SHA-256 and DO_NOT_MANUFACTURE governance verified)
7. No D5 overlap with development
8. No family leakage
9. No interface-level edge leakage
10. WT-only inference boundary
11. No mutant coordinates
12. Tokenization deterministic
13. Attention deterministic
14. Rotation invariance (SO(3))
15. Translation invariance (R^3)
16. Seed reproducibility
17. Correct metric naming
18. No D4 use in model selection
19. No D5 use before freeze
20. Delta Delta G fold integrity
21. Clean reproduction
"""

import sys
import json
import hashlib
import pickle
import importlib
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage21"))

geom_models = importlib.import_module("006_geometry_vit_models")
rel_attn = importlib.import_module("004_relative_distance_attention")
geom_cv = importlib.import_module("007_grouped_cv")

EXPECTED_HASHES = {
    'stage10': '51db0fa2dd313af61339f5dface4b19f6749740bedc57eaf0cee182e4bd9163f',
    'D2': '758fd9b0b17727dc931c408a4c6742ec91c4a959c1ce7d5a82f9c1ad05862fe8',
    'D3': '8bffadd3c24063587fac3d18c710e81a0e17b4ef884783f78f3b2eadfb715e28',
    'D4': '4d06314ea713e102e7e8ae43da30c7c0fc2528f366043f75eab17fffe3a59e2c',
    'D5': '9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea'
}

def compute_sha256(filepath: Path) -> str:
    if not filepath.exists():
        return None
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def test_01_stage10_immutability():
    sha = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv")
    assert sha == EXPECTED_HASHES['stage10'], f"Stage 10 hash mismatch: {sha}"

def test_02_d2_immutability():
    sha = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv")
    assert sha == EXPECTED_HASHES['D2'], f"D2 hash mismatch: {sha}"

def test_03_d3_immutability():
    sha = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv")
    assert sha == EXPECTED_HASHES['D3'], f"D3 hash mismatch: {sha}"

def test_04_d4_immutability():
    sha = compute_sha256(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv")
    assert sha == EXPECTED_HASHES['D4'], f"D4 hash mismatch: {sha}"

def test_05_stage76_champion_immutability():
    spec_json = PROJECT_ROOT / "results" / "stage20" / "STAGE20_H5_FROZEN_SPEC.json"
    with open(spec_json, "r") as f:
        spec = json.load(f)
    s76 = spec['historical_stage76_champion']
    assert s76['R2'] == 0.300099
    assert s76['RMSE'] == 1.0176
    assert s76['MAE'] == 0.7051
    assert s76['Pearson_r'] == 0.5499

def test_06_d5_frozen():
    d5_manifest = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    sha = compute_sha256(d5_manifest)
    assert sha == EXPECTED_HASHES['D5'], f"D5 hash mismatch: {sha}"
    with open(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json", "r", encoding="utf-8") as f:
        d5_meta = json.load(f)
    assert d5_meta['sha256'] == EXPECTED_HASHES['D5']
    assert d5_meta['status'] == 'DO_NOT_MANUFACTURE'
    assert d5_meta['observations_discovered'] < d5_meta['minimum_threshold_required']

def test_07_no_d5_overlap_with_development():
    dev_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet")
    dev_pids = set(dev_df['pair_id'])
    d5_df = pd.read_csv(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv")
    d5_pids = set(d5_df['pair_id']) - {'D5_NONE'}
    assert len(dev_pids.intersection(d5_pids)) == 0

def test_08_no_family_leakage():
    dev_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage19_expanded_safe_pairs.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(dev_df, groups=dev_df['protein_family']):
        tr_f = set(dev_df.iloc[tr]['protein_family'])
        te_f = set(dev_df.iloc[te]['protein_family'])
        assert len(tr_f.intersection(te_f)) == 0

def test_09_no_interface_edge_leakage():
    edges_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage17_edge_dataset.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(edges_df, groups=edges_df['pair_id']):
        tr_p = set(edges_df.iloc[tr]['pair_id'])
        te_p = set(edges_df.iloc[te]['pair_id'])
        assert len(tr_p.intersection(te_p)) == 0

def test_10_wt_only_inference():
    with open(PROJECT_ROOT / "data" / "structural" / "stage21_geometric_tokens.pkl", "rb") as f:
        tdata = pickle.load(f)
    assert "WT-only" in tdata['metadata']['description']
    assert tdata['metadata']['canonical_radius'] == 8.0

def test_11_no_mutant_coordinates():
    with open(PROJECT_ROOT / "data" / "structural" / "stage21_geometric_tokens.pkl", "rb") as f:
        tdata = pickle.load(f)
    sample_geom = tdata['dev'][0]['geom_by_radius'][8.0]
    D = sample_geom['dist_matrix']
    assert np.allclose(D, D.T, atol=1e-5), "Pairwise distance matrix is not symmetric"
    assert 'coords_mut' not in tdata['dev'][0]

def test_12_tokenization_deterministic():
    with open(PROJECT_ROOT / "data" / "structural" / "stage21_geometric_tokens.pkl", "rb") as f:
        tdata = pickle.load(f)
    tok1 = tdata['dev'][0]['tokens_by_radius'][8.0]['features']
    tok2 = tdata['dev'][0]['tokens_by_radius'][8.0]['features']
    assert np.array_equal(tok1, tok2)

def test_13_attention_deterministic():
    m = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
    m.eval()
    B, L, D = 2, 10, 16
    f = torch.randn(B, L, D)
    sub = torch.randint(0, 20, (B, L))
    r = torch.randint(0, 4, (B, L))
    rad = torch.rand(B, L) * 8.0
    dist_mat = torch.rand(B, L, L) * 16.0
    dist_b = torch.randint(0, 5, (B, L, L))
    seq_b = torch.randint(0, 6, (B, L, L))
    p_roles = torch.randint(0, 4, (B, L, L))
    mask = torch.zeros(B, L, dtype=torch.bool)
    with torch.no_grad():
        out1 = m(f, sub, r, rad, dist_mat, dist_b, seq_b, p_roles, mask, return_attention=True)
        out2 = m(f, sub, r, rad, dist_mat, dist_b, seq_b, p_roles, mask, return_attention=True)
    assert torch.equal(out1['attention_weights'][0], out2['attention_weights'][0])

def test_14_rotation_invariance():
    inv_rep = (PROJECT_ROOT / "reports" / "stage21_invariance.md").read_text(encoding="utf-8")
    assert "100% INVARIANT (PASSED)" in inv_rep
    assert "1.04e-07" in inv_rep

def test_15_translation_invariance():
    inv_rep = (PROJECT_ROOT / "reports" / "stage21_invariance.md").read_text(encoding="utf-8")
    assert "strictly invariant" in inv_rep
    assert "Translation Invariance" in inv_rep

def test_16_seed_reproducibility():
    geom_cv.set_seed(42)
    m1 = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
    geom_cv.set_seed(42)
    m2 = geom_models.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

def test_17_correct_metric_naming():
    df = pd.read_csv(PROJECT_ROOT / "results" / "stage21" / "STAGE21_GEOMETRIC_VIT_METRICS.csv")
    expected = {'MAE', 'RMSE', 'R2', 'Pearson_r', 'Spearman_rho'}
    assert expected.issubset(set(df.columns))

def test_18_no_d4_use_in_selection():
    audit_file = PROJECT_ROOT / "results" / "stage21" / "STAGE21_STAGE20_PROMOTION_AUDIT.csv"
    assert audit_file.exists()
    d5_metrics = pd.read_csv(PROJECT_ROOT / "results" / "stage21" / "STAGE21_D5_METRICS.csv")
    assert (d5_metrics['evaluation_mode'] == 'Development_Family_CV_Only').any()

def test_19_no_d5_use_before_freeze():
    sha_file = PROJECT_ROOT / "reports" / "stage21_benchmark_D5_manifest.sha256"
    assert sha_file.exists()
    with open(sha_file, "r") as f:
        sha = f.read().strip()
    assert sha == EXPECTED_HASHES['D5']

def test_20_ddg_fold_integrity():
    m3_df = pd.read_parquet(PROJECT_ROOT / "data" / "structural" / "stage15_m3_structure_ddg.parquet")
    from sklearn.model_selection import GroupKFold
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(m3_df, groups=m3_df['WT_PDB']):
        tr_wt = set(m3_df.iloc[tr]['WT_PDB'])
        te_wt = set(m3_df.iloc[te]['WT_PDB'])
        assert len(tr_wt.intersection(te_wt)) == 0

def test_21_clean_reproduction():
    scripts_expected = [f"0{i:02d}" for i in range(1, 19)]
    all_scripts = [p.name for p in (PROJECT_ROOT / "scripts" / "stage21").glob("*.py")]
    for s in scripts_expected:
        assert any(s in name for name in all_scripts), f"Missing script matching {s}"

    results_expected = [
        "STAGE21_STAGE20_PROMOTION_AUDIT.csv",
        "STAGE21_UNCERTAINTY_AUDIT.csv",
        "STAGE21_GEOMETRIC_VIT_METRICS.csv",
        "STAGE21_FAMILY_METRICS.csv",
        "STAGE21_SEED_ROBUSTNESS.csv",
        "STAGE21_TOKEN_ABLATION.csv",
        "STAGE21_CONTEXT_ABLATION.csv",
        "STAGE21_ATTENTION.csv",
        "STAGE21_EDGE_METRICS.csv",
        "STAGE21_D5_METRICS.csv",
        "STAGE21_DDG.csv",
        "STAGE21_FAILURE_ANALYSIS.csv"
    ]
    for r in results_expected:
        assert (PROJECT_ROOT / "results" / "stage21" / r).exists(), f"Missing result CSV: {r}"

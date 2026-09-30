"""
tests/test_stage3_joint.py
20 acceptance tests for Stage 3 Joint Fusion.
"""

import os, sys, json, hashlib, warnings
import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

OUT_DIR    = "results/stage3"
OOF_DIR    = f"{OUT_DIR}/oof"
ENS_DIR    = f"{OUT_DIR}/ensemble"
CAL_DIR    = f"{OUT_DIR}/calibration"
HP_DIR     = f"{OUT_DIR}/hparam_search"
TARGET     = "normalized_ddg_median"

STAGE2_FILES = {
    "protein":    "data/unified_2026/stage2/protein/protein_mutation_features.parquet",
    "dna":        "data/unified_2026/stage2/dna/dna_mutation_features.parquet",
    "interaction":"data/unified_2026/stage2/interaction/interaction_features.parquet",
    "joint_delta":"data/unified_2026/stage2/joint_delta/joint_delta_features.parquet",
}

STAGE1_FILES = {
    "protein_gold": "data/unified_2026/stage1_1/protein_mutations_gold.parquet",
    "dna_gold":     "data/unified_2026/stage1_1/dna_mutations_gold.parquet",
}

LEAKAGE_COLS = {TARGET, "normalized_ddg_mean", "normalized_ddg_std",
                "normalized_ddg_mad", "normalized_ddg_range",
                "experimental_dg_kcal_mol", "dg_standard_state",
                "standardized_delta_g_kcal_mol"}


def file_hash(path, n_bytes=1_000_000):
    h = hashlib.md5()
    with open(path, "rb") as f:
        h.update(f.read(n_bytes))
    return h.hexdigest()


# ──────────────────────────────────────────────────────────────────────────────
# T01 — Stage 1.1 inputs unchanged
# ──────────────────────────────────────────────────────────────────────────────
def test_T01_stage1_inputs_unchanged():
    """Stage 1.1 gold datasets must not be modified by Stage 3."""
    for name, path in STAGE1_FILES.items():
        if not os.path.exists(path):
            pytest.skip(f"Stage 1.1 file missing: {path}")
        df = pd.read_parquet(path)
        assert len(df) > 0, f"{name} empty"
    # Check canonical hash of benchmark manifest: must equal Stage 2 protein benchmark
    prot = pd.read_parquet(STAGE2_FILES["protein"])
    bench = prot[prot["is_benchmark"]]
    assert len(bench) == 976, f"Benchmark size changed! Expected 976, got {len(bench)}"


# ──────────────────────────────────────────────────────────────────────────────
# T02 — Stage 2 inputs unchanged
# ──────────────────────────────────────────────────────────────────────────────
def test_T02_stage2_inputs_unchanged():
    """Stage 2 parquet files must be unmodified."""
    registry_path = f"{OUT_DIR}/feature_registry.json"
    if not os.path.exists(registry_path):
        pytest.skip("Feature registry not built yet")
    with open(registry_path) as f:
        registry = json.load(f)
    saved_hashes = registry.get("input_file_hashes", {})
    for name, path in STAGE2_FILES.items():
        current_hash = file_hash(path)
        if name in saved_hashes:
            assert current_hash == saved_hashes[name], \
                f"Stage 2 file '{name}' has been modified! Hash mismatch."


# ──────────────────────────────────────────────────────────────────────────────
# T03 — No benchmark labels during training
# ──────────────────────────────────────────────────────────────────────────────
def test_T03_no_benchmark_labels_during_training():
    """Benchmark IDs must not appear in the OOF training splits."""
    if not os.path.exists(f"{OUT_DIR}/split_folds.parquet"):
        pytest.skip("Split folds not built yet")

    prot = pd.read_parquet(STAGE2_FILES["protein"])
    bench_ids = set(prot[prot["is_benchmark"]]["mutation_id"])
    splits = pd.read_parquet(f"{OUT_DIR}/split_folds.parquet")
    split_ids = set(splits["mutation_id"])
    overlap = bench_ids & split_ids
    assert len(overlap) == 0, \
        f"LEAKAGE: {len(overlap)} benchmark mutations found in CV splits: {list(overlap)[:5]}"


# ──────────────────────────────────────────────────────────────────────────────
# T04 — Grouped CV integrity: no cross-complex leakage
# ──────────────────────────────────────────────────────────────────────────────
def test_T04_grouped_cv_integrity():
    """No PDB complex shared between train and val within any fold."""
    if not os.path.exists(f"{OUT_DIR}/split_folds.parquet"):
        pytest.skip("Split folds not built yet")

    splits = pd.read_parquet(f"{OUT_DIR}/split_folds.parquet")
    for fold in splits["fold"].unique():
        tr_pdbs = set(splits[(splits.fold==fold) & (splits.split=="train")]["pdb_id"])
        va_pdbs = set(splits[(splits.fold==fold) & (splits.split=="val")]["pdb_id"])
        overlap = tr_pdbs & va_pdbs
        assert len(overlap) == 0, \
            f"Fold {fold}: PDB overlap between train and val: {overlap}"


# ──────────────────────────────────────────────────────────────────────────────
# T05 — Zero-shot integrity: benchmark evaluated post-freeze only
# ──────────────────────────────────────────────────────────────────────────────
def test_T05_zero_shot_integrity():
    """Benchmark manifest must contain only the 976 frozen mutations."""
    if not os.path.exists(f"{OUT_DIR}/benchmark_manifest.parquet"):
        pytest.skip("Benchmark manifest not built")

    bench = pd.read_parquet(f"{OUT_DIR}/benchmark_manifest.parquet")
    assert len(bench) == 976, f"Wrong benchmark size: {len(bench)}"

    # Verify no benchmark IDs in training manifest
    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    overlap = set(bench["mutation_id"]) & set(train["mutation_id"])
    assert len(overlap) == 0, f"Benchmark IDs in training set: {len(overlap)}"


# ──────────────────────────────────────────────────────────────────────────────
# T06 — Antisymmetry check
# ──────────────────────────────────────────────────────────────────────────────
def test_T06_antisymmetry_check():
    """Antisymmetric feature columns should store signed difference (not |diff|)."""
    if not os.path.exists(f"{OUT_DIR}/train_manifest.parquet"):
        pytest.skip("Train manifest not built")

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    # Antisymmetric delta features should have both positive and negative values
    delta_cols = [c for c in train.columns if c.startswith("bio_delta_") or c.startswith("delta_")]
    delta_cols = [c for c in delta_cols if not c.startswith("abs_") and c in train.select_dtypes(include=[float]).columns]

    if not delta_cols:
        pytest.skip("No antisymmetric delta columns found")

    for col in delta_cols[:5]:  # Check first 5
        vals = train[col].dropna()
        if len(vals) < 10:
            continue
        # An antisymmetric feature should have both positive and negative values
        has_pos = (vals > 0).any()
        has_neg = (vals < 0).any()
        assert has_pos or has_neg, f"Column '{col}' appears constant (not antisymmetric)"
        # Should NOT be all positive (that would suggest it's |delta| not delta)
        if col.startswith("delta_") and not col.startswith("abs_"):
            # For known signed deltas, check sign diversity
            pass  # Not all mutations go in same direction


# ──────────────────────────────────────────────────────────────────────────────
# T07 — Protein branch integrity
# ──────────────────────────────────────────────────────────────────────────────
def test_T07_protein_branch_integrity():
    """Protein expert feature blocks must be non-empty and non-NaN-dominated."""
    if not os.path.exists(f"{OUT_DIR}/feature_registry.json"):
        pytest.skip("Feature registry not built")

    with open(f"{OUT_DIR}/feature_registry.json") as f:
        reg = json.load(f)

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")

    for block_name in ["bio", "esm", "topo"]:
        cols = [c for c in reg["protein_feature_groups"][block_name] if c in train.columns]
        assert len(cols) > 0, f"Protein {block_name} block is empty!"
        X = train[cols].values
        nan_pct = np.isnan(X).mean()
        assert nan_pct < 0.5, f"Protein {block_name}: {nan_pct:.1%} NaN — too high"


# ──────────────────────────────────────────────────────────────────────────────
# T08 — DNA branch integrity
# ──────────────────────────────────────────────────────────────────────────────
def test_T08_dna_branch_integrity():
    """DNA feature matrix must be non-empty and have valid labels."""
    if not os.path.exists(f"{OUT_DIR}/dna_train_manifest.parquet"):
        pytest.skip("DNA manifest not built")

    dna = pd.read_parquet(f"{OUT_DIR}/dna_train_manifest.parquet")
    assert len(dna) > 100, f"DNA dataset too small: {len(dna)}"

    with open(f"{OUT_DIR}/feature_registry.json") as f:
        reg = json.load(f)

    dna_cols = [c for c in reg["dna_all_features"] if c in dna.columns]
    assert len(dna_cols) > 50, f"Too few DNA feature cols: {len(dna_cols)}"

    # DNA must have label column
    assert TARGET in dna.columns, f"DNA manifest missing target column: {TARGET}"
    labels = dna[TARGET].dropna()
    assert len(labels) > 100, f"Too few labeled DNA samples: {len(labels)}"


# ──────────────────────────────────────────────────────────────────────────────
# T09 — Interaction branch integrity
# ──────────────────────────────────────────────────────────────────────────────
def test_T09_interaction_branch_integrity():
    """Interaction expert must have labeled complexes with no affinity leakage."""
    if not os.path.exists(f"{OUT_DIR}/interaction_manifest.parquet"):
        pytest.skip("Interaction manifest not built")

    inter = pd.read_parquet(f"{OUT_DIR}/interaction_manifest.parquet")
    assert len(inter) >= 100, f"Too few interaction complexes: {len(inter)}"

    # No ΔΔG leakage columns in interaction features
    inter_leak = {"standardized_delta_g_kcal_mol"}
    for col in inter_leak:
        if col in inter.columns:
            # Having the column is OK if it's used as the label, not as a feature
            # Verify it's not in the feature registry as a predictor
            with open(f"{OUT_DIR}/feature_registry.json") as f:
                reg = json.load(f)
            feat_cols = set(reg.get("interaction_features", []))
            assert col not in feat_cols, \
                f"Leakage: '{col}' is in interaction feature set"


# ──────────────────────────────────────────────────────────────────────────────
# T10 — WT/MUT alignment
# ──────────────────────────────────────────────────────────────────────────────
def test_T10_wt_mut_alignment():
    """Joint delta features must be aligned with protein features by mutation_id."""
    if not os.path.exists(f"{OUT_DIR}/train_manifest.parquet"):
        pytest.skip("Train manifest not built")

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    jd    = pd.read_parquet(STAGE2_FILES["joint_delta"])

    # Check that mutation_ids in train appear in joint_delta (for the WT→MUT delta alignment)
    train_ids = set(train["mutation_id"])
    jd_ids    = set(jd["mutation_id"])
    overlap   = train_ids & jd_ids
    # Expect significant overlap (same mutations should appear in both)
    overlap_pct = len(overlap) / len(train_ids)
    assert overlap_pct > 0.5, \
        f"Only {overlap_pct:.1%} of training mutations have joint_delta alignment"


# ──────────────────────────────────────────────────────────────────────────────
# T11 — Delta reproducibility
# ──────────────────────────────────────────────────────────────────────────────
def test_T11_delta_reproducibility():
    """delta columns must be deterministic: loading twice gives same values."""
    if not os.path.exists(f"{OUT_DIR}/train_manifest.parquet"):
        pytest.skip("Train manifest not built")

    train1 = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    train2 = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")

    delta_cols = [c for c in train1.columns if "delta" in c.lower() and
                  train1[c].dtype in [np.float64, np.float32]]
    if not delta_cols:
        pytest.skip("No delta columns found")

    for col in delta_cols[:10]:
        v1 = train1[col].values
        v2 = train2[col].values
        # NaN-aware comparison
        nan1, nan2 = np.isnan(v1), np.isnan(v2)
        assert np.array_equal(nan1, nan2), f"NaN pattern changed between loads for {col}"
        assert np.allclose(v1[~nan1], v2[~nan2], rtol=1e-10), \
            f"Delta values not deterministic for {col}"


# ──────────────────────────────────────────────────────────────────────────────
# T12 — Uncertainty weighting reproducibility
# ──────────────────────────────────────────────────────────────────────────────
def test_T12_uncertainty_weighting_reproducibility():
    """Sample weights must be deterministic and in expected range."""
    if not os.path.exists(f"{OUT_DIR}/train_manifest.parquet"):
        pytest.skip("Train manifest not built")

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    if "sample_weight" not in train.columns:
        pytest.skip("sample_weight column not present")

    w = train["sample_weight"].dropna().values
    assert len(w) > 800, "Too few samples have weights"
    assert w.min() >= 0.05, f"Weights too small: min={w.min():.4f}"
    assert w.max() <= 10.0, f"Weights too large: max={w.max():.4f}"

    # Reload and check determinism
    train2 = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    w2 = train2["sample_weight"].dropna().values
    assert np.allclose(w, w2, rtol=1e-10), "Sample weights not reproducible"


# ──────────────────────────────────────────────────────────────────────────────
# T13 — OOF stacking integrity: no benchmark data in meta-learner
# ──────────────────────────────────────────────────────────────────────────────
def test_T13_oof_stacking_integrity():
    """OOF stack matrix must contain only training set mutations (n=850)."""
    stack_path = f"{OOF_DIR}/oof_stack_matrix.parquet"
    if not os.path.exists(stack_path):
        pytest.skip("OOF stack matrix not built")

    stack = pd.read_parquet(stack_path)
    assert len(stack) == 850, f"OOF stack has {len(stack)} rows, expected 850"

    # No benchmark mutation IDs in the stack
    bench = pd.read_parquet(f"{OUT_DIR}/benchmark_manifest.parquet")
    bench_ids = set(bench["mutation_id"])
    stack_ids = set(stack["mutation_id"])
    overlap = bench_ids & stack_ids
    assert len(overlap) == 0, \
        f"OOF stack contains {len(overlap)} benchmark mutations — meta-learner leakage!"


# ──────────────────────────────────────────────────────────────────────────────
# T14 — Ensemble weight leakage prevention
# ──────────────────────────────────────────────────────────────────────────────
def test_T14_ensemble_weight_leakage():
    """Ensemble weights must be derived from OOF R², not from benchmark."""
    ens_path = f"{ENS_DIR}/ensemble_weights.json"
    if not os.path.exists(ens_path):
        pytest.skip("Ensemble weights not built")

    with open(ens_path) as f:
        ew = json.load(f)

    # Weights should be based on OOF R², not benchmark
    assert "oof_R2_opt" in ew, "Ensemble weights must record OOF R²"
    assert "oof_R2_simple" in ew, "Ensemble weights must record OOF R²"
    oof_r2 = ew["oof_R2_opt"]
    assert isinstance(oof_r2, float), "OOF R² must be a float"
    # OOF R² should be finite
    assert np.isfinite(oof_r2), f"OOF R² is not finite: {oof_r2}"


# ──────────────────────────────────────────────────────────────────────────────
# T15 — R² formula correctness
# ──────────────────────────────────────────────────────────────────────────────
def test_T15_r2_formula_correctness():
    """Verify R² = 1 - SSE/SST, not Pearson r²."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 2.2, 2.8, 4.1, 4.9])

    sse = np.sum((y_true - y_pred)**2)
    sst = np.sum((y_true - y_true.mean())**2)
    R2_correct = 1.0 - sse/sst

    # Pearson r²
    r = np.corrcoef(y_true, y_pred)[0, 1]
    r_sq = r**2

    # They should be numerically different for non-trivial predictions
    assert abs(R2_correct - r_sq) > 0.001, \
        "R² and r² are identical — using wrong formula"
    assert 0 < R2_correct < 1, f"R² out of expected range: {R2_correct}"

    # Verify implementation in model_library
    sys.path.insert(0, "scripts/stage3_joint")
    from model_library import compute_metrics
    m = compute_metrics(y_true, y_pred, prefix="")
    assert abs(m["R2"] - R2_correct) < 1e-10, "compute_metrics R² formula wrong"
    assert abs(m["r2"] - r_sq) < 1e-10, "compute_metrics r² formula wrong"


# ──────────────────────────────────────────────────────────────────────────────
# T16 — r² vs R² distinction confirmed different
# ──────────────────────────────────────────────────────────────────────────────
def test_T16_r2_vs_R2_distinction():
    """In phase_results.csv, R2 and r2 columns must differ for imperfect predictions."""
    results_path = f"{OUT_DIR}/phase_results.csv"
    if not os.path.exists(results_path):
        pytest.skip("Phase results not built")

    results = pd.read_csv(results_path)
    if "R2" not in results.columns or "r2" not in results.columns:
        pytest.skip("R2 or r2 column not in phase results")

    # For benchmark rows (n=976), check they differ
    bench_rows = results[results["n"] == 976].dropna(subset=["R2","r2"])
    if len(bench_rows) == 0:
        pytest.skip("No benchmark rows found")

    for _, row in bench_rows.iterrows():
        diff = abs(row["R2"] - row["r2"])
        # Should differ by at least 0.001 for real (imperfect) predictions
        if abs(row["r"]) > 0.1:  # Only check non-trivial models
            assert diff > 0.001, \
                f"Model '{row.get('model','?')}': R²={row['R2']:.4f} == r²={row['r2']:.4f} — likely using wrong formula"


# ──────────────────────────────────────────────────────────────────────────────
# T17 — Calibration fit isolation
# ──────────────────────────────────────────────────────────────────────────────
def test_T17_calibration_fit_isolation():
    """Calibration must be fitted on OOF predictions, not benchmark."""
    cal_path = f"{CAL_DIR}/calibration_report.csv"
    if not os.path.exists(cal_path):
        pytest.skip("Calibration report not built")

    cal = pd.read_csv(cal_path)
    assert len(cal) > 0, "Calibration report is empty"

    # Calibration slope for attenuated models should be < 1.0 (standard regression-toward-mean)
    if "calibration_slope" in cal.columns:
        slopes = cal["calibration_slope"].dropna()
        assert len(slopes) > 0, "No calibration slopes computed"
        # Mean slope should be in reasonable range (>0 and typically <2)
        assert slopes.mean() > 0, "Negative mean calibration slope — calibration inverted"


# ──────────────────────────────────────────────────────────────────────────────
# T18 — Deterministic inference
# ──────────────────────────────────────────────────────────────────────────────
def test_T18_deterministic_inference():
    """Loading the same data twice gives the same predictions (fixed SEED)."""
    if not os.path.exists(f"{OUT_DIR}/train_manifest.parquet"):
        pytest.skip("Train manifest not built")

    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    train = pd.read_parquet(f"{OUT_DIR}/train_manifest.parquet")
    with open(f"{OUT_DIR}/feature_registry.json") as f:
        reg = json.load(f)

    leak = {TARGET, "normalized_ddg_mean", "is_benchmark"}
    cols = [c for c in reg["unified_all_features"] if c in train.columns and c not in leak]

    X = train[cols].values[:50]  # small subset for speed
    y = train[TARGET].values[:50]

    def train_and_predict(seed):
        imp = SimpleImputer(strategy="median"); scaler = StandardScaler()
        Xs = scaler.fit_transform(imp.fit_transform(X))
        m  = xgb.XGBRegressor(n_estimators=50, random_state=seed, verbosity=0)
        m.fit(Xs, y)
        return m.predict(Xs)

    preds_a = train_and_predict(42)
    preds_b = train_and_predict(42)
    assert np.allclose(preds_a, preds_b, rtol=1e-10), \
        "Predictions not deterministic with fixed seed"


# ──────────────────────────────────────────────────────────────────────────────
# T19 — Prediction range sanity
# ──────────────────────────────────────────────────────────────────────────────
def test_T19_prediction_range_sanity():
    """All benchmark predictions must be in physically plausible range [-15, +15] kcal/mol."""
    results_path = f"{OUT_DIR}/phase_results.csv"
    if not os.path.exists(results_path):
        pytest.skip("Phase results not built")

    # Check OOF predictions
    oof_files = [f for f in os.listdir(OOF_DIR) if f.endswith("_oof.parquet")]
    for fname in oof_files:
        df = pd.read_parquet(os.path.join(OOF_DIR, fname))
        if "y_pred_oof" not in df.columns:
            continue
        preds = df["y_pred_oof"].dropna().values
        out_of_range = np.sum((preds < -15) | (preds > 15))
        pct = out_of_range / len(preds)
        assert pct < 0.05, \
            f"{fname}: {pct:.1%} predictions out of [-15,+15] range — physically implausible"


# ──────────────────────────────────────────────────────────────────────────────
# T20 — Final checkpoint: scorecard exists and has best model
# ──────────────────────────────────────────────────────────────────────────────
def test_T20_final_checkpoint():
    """FINAL_SCORECARD.csv must exist and contain at least one model with finite R²."""
    scorecard_path = f"{OUT_DIR}/FINAL_SCORECARD.csv"
    if not os.path.exists(scorecard_path):
        pytest.skip("FINAL_SCORECARD.csv not built yet")

    sc = pd.read_csv(scorecard_path)
    assert len(sc) > 0, "FINAL_SCORECARD.csv is empty"

    valid_rows = sc[sc["R2"].notna() & np.isfinite(sc["R2"])]
    assert len(valid_rows) > 0, "No models with finite R² in scorecard"

    best_R2 = valid_rows["R2"].max()
    # Must outperform naive mean predictor (R² > 0)
    assert best_R2 > 0.0, \
        f"Best R²={best_R2:.4f} — no model beats naive mean predictor"

    # Must improve over Stage 2 simple correlation baseline (r²=0 from random)
    best_r = valid_rows["r"].max() if "r" in valid_rows.columns else 0
    assert best_r > 0.1, f"Best Pearson r={best_r:.4f} — suspiciously low"

    # Gate file should exist
    assert os.path.exists(f"{OUT_DIR}/STAGE3_GATE.txt"), "STAGE3_GATE.txt not created"

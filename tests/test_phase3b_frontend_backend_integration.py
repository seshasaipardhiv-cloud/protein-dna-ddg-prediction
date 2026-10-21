"""
Phase 3B Integration and Acceptance Test Suite.

Verifies end-to-end integration between the structural-perturbation backend
and the frontend for Phase 3 models and repaired v3 empirical targets:
1. CORS configuration for production (pdna-explorer.onrender.com) and local dev.
2. Model status reporting Phase 3 model & dataset artifacts.
3. Benchmark summary serving the Phase 3 comparison metrics.
4. Prediction payload including phase3_predictions alongside repaired v3 ground truth.
5. Structural consistency across Net Delta Contacts, Delta BSA, and Interface RMSD.
6. Graceful handling of novel mutations (fallback live tabular inference).
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "back-end"))

import importlib.util
backend_main_path = ROOT / "back-end" / "main.py"
spec = importlib.util.spec_from_file_location("backend_main_phase3b", backend_main_path)
backend_mod = importlib.util.module_from_spec(spec)
sys.modules["backend_main_phase3b"] = backend_mod
spec.loader.exec_module(backend_mod)
app = backend_mod.app

client = TestClient(app)


def test_cors_production_origin():
    """Verify CORS headers for deployed frontend."""
    headers = {
        "Origin": "https://pdna-explorer.onrender.com",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }
    res = client.options("/api/predict", headers=headers)
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "https://pdna-explorer.onrender.com"
    assert res.headers.get("access-control-allow-credentials") == "true"


def test_cors_local_dev_origin():
    """Verify CORS headers for local Vite dev server."""
    headers = {
        "Origin": "http://localhost:5173",
        "Access-Control-Request-Method": "GET",
    }
    res = client.options("/api/health", headers=headers)
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_models_status_phase3_artifacts():
    """Verify Phase 3 model status reports repaired v3 targets and OOF predictions."""
    res = client.get("/api/models/status")
    assert res.status_code == 200
    data = res.json()
    artifacts = data["artifacts"]

    assert "Phase3_Canonical_Repaired_Targets" in artifacts
    assert artifacts["Phase3_Canonical_Repaired_Targets"]["available"] is True
    assert artifacts["Phase3_Canonical_Repaired_Targets"]["n_pairs"] == 303

    assert "Phase3_Canonical_OOF_Predictions" in artifacts
    assert artifacts["Phase3_Canonical_OOF_Predictions"]["available"] is True

    assert "Phase3_Benchmark_Summary" in artifacts
    assert artifacts["Phase3_Benchmark_Summary"]["available"] is True


def test_benchmark_summary_phase3_metrics():
    """Verify benchmark summary serves Phase 3 model comparison table."""
    res = client.get("/api/benchmark/summary")
    assert res.status_code == 200
    data = res.json()
    rows = data["rows"]
    assert len(rows) > 0

    targets = [r.get("Target") for r in rows]
    # Check that key Phase 3 targeted regression targets are present
    assert any("BSA" in str(t) or "bsa" in str(t).lower() for t in targets)
    assert any("Contact" in str(t) or "contact" in str(t).lower() for t in targets)
    assert any("RMSD" in str(t) or "rmsd" in str(t).lower() for t in targets)

    # Check that best model column reflects Phase 3 champions
    best_models = [r.get("Best_Model") for r in rows]
    assert any("Phase3" in str(m) or "Phase 3" in str(m) for m in best_models)


def test_predict_empirical_phase3_predictions():
    """Verify /api/predict returns full phase3_predictions dictionary for 3QNO A567Y."""
    payload = {
        "pdb_id": "3QNO",
        "mutation": {
            "mutation_type": "protein",
            "chain": "A",
            "residue_number": 567,
            "original_code": "A",
            "new_code": "Y",
        }
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    assert "empirical_data" in data
    emp = data["empirical_data"]
    assert emp is not None
    assert emp["quality_tier"] == "GOLD"

    # Repaired v3 targets satisfy exact physical conservation: delta_bsa == 35.0 * delta_contacts
    targets = emp["targets"]
    assert targets["delta_contacts"] is not None
    assert targets["delta_bsa"] is not None
    assert abs(targets["delta_bsa"] - 35.0 * targets["delta_contacts"]) < 1e-4
    assert targets["interface_rmsd"] is not None

    # Phase 3 ML Predictions dictionary
    assert "phase3_predictions" in emp
    p3 = emp["phase3_predictions"]
    assert p3 is not None

    required_p3_keys = [
        "delta_contacts",
        "delta_bsa",
        "interface_rmsd",
        "internal_deformation_8A",
        "ca_displacement",
        "delta_mut_res_sasa",
        "contacts_lost",
        "contacts_gained",
    ]
    for key in required_p3_keys:
        assert key in p3, f"Missing Phase 3 prediction key: {key}"
        entry = p3[key]
        assert "value" in entry
        assert "unit" in entry
        assert "model" in entry

    # Check reasonable values for key targets
    assert -25.0 < p3["delta_contacts"]["value"] < 25.0
    assert -2000.0 < p3["delta_bsa"]["value"] < 2000.0
    assert 0.0 <= p3["interface_rmsd"]["value"] < 15.0


def test_predict_novel_mutation_no_leakage():
    """Verify novel mutation returns live tabular predictions and omits false empirical profile."""
    payload = {
        "pdb_id": "3QNO",
        "mutation": {
            "mutation_type": "protein",
            "chain": "A",
            "residue_number": 100,
            "original_code": "E",
            "new_code": "K",
        }
    }
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    # Empirical data must be None (no ground truth or Phase 3 OOF for novel mutations)
    assert data["empirical_data"] is None

    # Live model predictions should be generated
    assert "model_predictions" in data
    assert "H5_tabular" in data["model_predictions"]
    live_h5 = data["model_predictions"]["H5_tabular"]
    assert live_h5["internal_deformation_8A"] > 0
    assert live_h5["sigma_calibrated"] > 0

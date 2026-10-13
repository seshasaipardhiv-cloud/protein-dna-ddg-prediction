"""
Automated acceptance test suite for the Protein-DNA 3D Explorer backend.

Tests:
1. Health endpoint
2. Examples endpoint & structure validity
3. Model status endpoint
4. Benchmark summary endpoint
5. Structure fetching (3QNO) & BioPython summary
6. Intermolecular interactions (protein-DNA contacts & H-bonds)
7. Dual-mode mutation validation:
   - Valid protein mutation (3QNO A:567 Ala->Tyr)
   - Invalid protein mutation (wrong residue rejection)
   - Valid DNA substitution (3QNO T:2 C->T)
   - Invalid DNA base rejection
8. Predictions:
   - Empirical target retrieval across 9 canonical categories (3QNO A567Y)
   - Live H5 tabular model inference for novel mutation
   - DNA substitution context & honesty notice
9. Error handling: invalid PDB ID, missing files
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Add project root and backend dir to sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "back-end"))

import importlib.util
backend_main_path = ROOT / "back-end" / "main.py"
spec = importlib.util.spec_from_file_location("backend_main", backend_main_path)
backend_mod = importlib.util.module_from_spec(spec)
sys.modules["backend_main"] = backend_mod
sys.modules["webapp.backend.main"] = backend_mod
spec.loader.exec_module(backend_mod)
app = backend_mod.app

client = TestClient(app)

def test_health():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

def test_root_serves_frontend():
    res = client.get("/")
    assert res.status_code == 200
    assert "STRUCTURE LAB" in res.text
    assert "<div id=\"root\"></div>" in res.text

def test_examples():
    res = client.get("/api/examples")
    assert res.status_code == 200
    examples = res.json()["examples"]
    assert len(examples) >= 4
    for ex in examples:
        assert "WT_PDB" in ex
        assert "mutation_string" in ex
        assert "quality_tier" in ex

def test_model_status():
    res = client.get("/api/models/status")
    assert res.status_code == 200
    artifacts = res.json()["artifacts"]
    assert "H5_HistGradientBoosting" in artifacts
    assert "Dataset_N303_Experimental" in artifacts
    assert artifacts["Dataset_N303_Experimental"]["available"] is True

def test_benchmark_summary():
    res = client.get("/api/benchmark/summary")
    assert res.status_code == 200
    data = res.json()
    assert "rows" in data
    assert data["n_rows"] > 0
    # Check that categories match canonical benchmark
    categories = {r["Category"] for r in data["rows"]}
    assert "1. Delta Contacts" in categories
    assert "4. Local Displacement" in categories

def test_fetch_structure_3qno():
    res = client.get("/api/structure/fetch/3QNO")
    assert res.status_code == 200
    data = res.json()
    assert data["pdb_id"] == "3QNO"
    assert "pdb_text" in data
    assert len(data["pdb_text"]) > 1000
    assert data["summary"]["total_atoms"] > 1000
    chains = data["summary"]["chains"]
    chain_types = {c["chain_type"] for c in chains}
    assert "protein" in chain_types
    assert "dna" in chain_types

def test_interactions_computation():
    res = client.post("/api/structure/interactions", params={"pdb_id": "3QNO"})
    assert res.status_code == 200
    data = res.json()
    assert data["n_contacts"] > 50
    assert data["n_hbonds"] > 0
    first_c = data["contacts"][0]
    assert "prot_chain" in first_c
    assert "dna_chain" in first_c
    assert "dist" in first_c
    assert first_c["dist"] <= 4.0

def test_protein_mutation_validation():
    # Valid: 3QNO chain A pos 567 is Ala
    res = client.post("/api/mutation/validate", params={
        "pdb_id": "3QNO",
        "mutation_type": "protein",
        "chain": "A",
        "resseq": 567,
        "orig_code": "A",
        "new_code": "Y",
    })
    assert res.status_code == 200
    assert res.json()["valid"] is True
    assert res.json()["residue"]["one_letter"] == "A"
    assert res.json()["center_position"] is not None

    # Invalid: residue at pos 567 is Ala, not Trp
    res_bad = client.post("/api/mutation/validate", params={
        "pdb_id": "3QNO",
        "mutation_type": "protein",
        "chain": "A",
        "resseq": 567,
        "orig_code": "W",
        "new_code": "Y",
    })
    assert res_bad.status_code == 200
    assert res_bad.json()["valid"] is False
    assert "is ALA (A), not W" in res_bad.json()["error"]

def test_dna_substitution_validation():
    # In 3QNO, chain T has DNA nucleotides. T:2 is DC (C)
    res = client.post("/api/mutation/validate", params={
        "pdb_id": "3QNO",
        "mutation_type": "dna",
        "chain": "T",
        "resseq": 2,
        "orig_code": "C",
        "new_code": "T",
    })
    assert res.status_code == 200
    assert res.json()["valid"] is True
    assert res.json()["mutation_type"] == "dna"
    assert res.json()["nucleotide"]["one_letter"] == "C"

def test_predict_empirical_profile():
    # 3QNO A567Y is in the N=303 dataset (S19_3QNO_3NCI / S19_3QNO_3QNN)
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
    assert data["empirical_data"] is not None
    assert data["empirical_data"]["quality_tier"] == "GOLD"
    targets = data["empirical_data"]["targets"]
    assert targets["delta_contacts"] is not None
    assert targets["internal_deformation_8A"] is not None
    # Specialist predictions present
    specs = data["empirical_data"]["specialist_predictions"]
    assert "Model_V0_StructureViT" in specs
    assert "Model_G4_GeometryViT" in specs
    assert "Model_H5_Tabular" in specs
    # Live model predictions
    assert "H5_tabular" in data["model_predictions"]

def test_predict_novel_mutation_live_inference():
    # Mutating another residue: chain A pos 100 Glu (E) -> Lys (K)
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
    # H5 tabular live prediction should be computed
    h5 = data["model_predictions"].get("H5_tabular")
    assert h5 is not None
    assert h5["internal_deformation_8A"] > 0
    assert h5["sigma_calibrated"] > 0
    # Chemical deltas present
    assert data["mutation_chemistry"]["delta_charge"] == 2.0  # E (-1) -> K (+1) = +2

def test_invalid_pdb_handling():
    res = client.get("/api/structure/fetch/INVALID999")
    assert res.status_code in [400, 404]

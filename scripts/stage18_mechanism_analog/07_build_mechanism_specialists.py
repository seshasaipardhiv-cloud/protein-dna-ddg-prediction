"""
Stage 18 - Step 07: Configure 8 Biophysical Mechanism Specialists
================================================================
Per Stage 18 Section 8:
  Configures 8 mechanism-specific specialist estimators:
    1. Electrostatics Specialist
    2. Hydrogen Bonding Specialist
    3. Packing / Sterics Specialist
    4. Hydrophobic / Solvation Specialist
    5. Aromatic / Stacking Specialist
    6. DNA Geometry Specialist
    7. Interface Topology Specialist
    8. Generic Structural Specialist
  Each specialist is tailored with channel-specific regularization and loss weighting,
  and outputs:
    - prediction: y_hat_k(x)
    - confidence: c_k(x)
    - manifold distance / OOD: d_k(x)
    - support count
  Saves specialist architectures and configurations in models/stage18/specialists_config.json.
"""

import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

SPECIALISTS = {
    "electrostatics": {
        "id": 1,
        "name": "Electrostatics Specialist",
        "channel_dim": 32,
        "model_type": "Ridge_GBDT_Hybrid",
        "reg_alpha": 1.5,
        "n_estimators": 80,
        "max_depth": 3,
        "learning_rate": 0.04,
        "description": "Learns Coulombic interactions, charge complementarity, and pKa shifts."
    },
    "hbond": {
        "id": 2,
        "name": "Hydrogen Bonding Specialist",
        "channel_dim": 32,
        "model_type": "ElasticNet_GBDT_Hybrid",
        "reg_alpha": 1.0,
        "l1_ratio": 0.3,
        "n_estimators": 80,
        "max_depth": 3,
        "learning_rate": 0.04,
        "description": "Learns donor/acceptor geometric pairing and directional H-bond network changes."
    },
    "packing": {
        "id": 3,
        "name": "Packing & Sterics Specialist",
        "channel_dim": 32,
        "model_type": "Ridge_GBDT_Hybrid",
        "reg_alpha": 2.0,
        "n_estimators": 75,
        "max_depth": 3,
        "learning_rate": 0.035,
        "description": "Learns steric clashes, cavity formation, and local atomic packing density."
    },
    "hydrophobic": {
        "id": 4,
        "name": "Hydrophobic & Solvation Specialist",
        "channel_dim": 32,
        "model_type": "ElasticNet_GBDT_Hybrid",
        "reg_alpha": 1.2,
        "l1_ratio": 0.2,
        "n_estimators": 75,
        "max_depth": 3,
        "learning_rate": 0.04,
        "description": "Learns hydrophobic burial, solvent desolvation, and polarity changes."
    },
    "aromatic": {
        "id": 5,
        "name": "Aromatic & Pi-Stacking Specialist",
        "channel_dim": 32,
        "model_type": "Ridge_GBDT_Hybrid",
        "reg_alpha": 1.0,
        "n_estimators": 70,
        "max_depth": 3,
        "learning_rate": 0.04,
        "description": "Learns pi-pi stacking, cation-pi interactions, and nucleic base ring stacking."
    },
    "dna_geometry": {
        "id": 6,
        "name": "DNA Geometry Specialist",
        "channel_dim": 32,
        "model_type": "Ridge_GBDT_Hybrid",
        "reg_alpha": 2.0,
        "n_estimators": 70,
        "max_depth": 3,
        "learning_rate": 0.035,
        "description": "Learns DSSR groove widths, base-pair helical parameters, and backbone bending."
    },
    "topology": {
        "id": 7,
        "name": "Interface Topology Specialist",
        "channel_dim": 32,
        "model_type": "ElasticNet_GBDT_Hybrid",
        "reg_alpha": 1.5,
        "l1_ratio": 0.25,
        "n_estimators": 75,
        "max_depth": 3,
        "learning_rate": 0.04,
        "description": "Learns persistent homology, interface contact rewiring, and graph degree centrality."
    },
    "generic": {
        "id": 8,
        "name": "Generic Structural Context Specialist",
        "channel_dim": 64,
        "model_type": "Ridge_GBDT_Hybrid",
        "reg_alpha": 3.0,
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.03,
        "description": "Learns global evolutionary conservation, B-factors, and secondary structure."
    }
}


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 07: CONFIGURE 8 BIOPHYSICAL MECHANISM SPECIALISTS")
    print("=" * 80)

    for k, spec in SPECIALISTS.items():
        print(f"  [{spec['id']}/8] {spec['name']:<38} (Dim: {spec['channel_dim']:2d}) -> {spec['model_type']}")

    config_path = "models/stage18/specialists_config.json"
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        json.dump(SPECIALISTS, f, indent=2)

    print(f"\nSaved specialists configuration to {config_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()

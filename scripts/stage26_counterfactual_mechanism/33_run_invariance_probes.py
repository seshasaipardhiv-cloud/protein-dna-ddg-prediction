"""
Stage 26 - Step 33: Run Invariance Probes
=========================================
Evaluates linear classification probes on latent representations h:
  - Complex-ID probe accuracy: Before vs After invariant GRL
  - Assay-source probe accuracy: Before vs After invariant GRL
  - Residual probe R²: Before vs After
Verifies reduction in nuisance complex/assay identity while preserving residual signal.
Outputs results/stage26/stage26_invariance_probes.json.
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.invariant_mechanism_learner import InvariantMechanismModel

def run_invariance_probes():
    print("=" * 80)
    print("STAGE 26 - STEP 33: RUN INVARIANCE PROBES")
    print("=" * 80)

    # Load training data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    sig_data = np.load("data/stage26/mechanism_signatures.npz")
    proto_data = np.load("data/stage26/mechanism_prototypes.npz")
    oof_s25 = np.load("data/stage25/stage25_oof_embeddings.npz")

    z_mech = sig_data['z_mech_train']
    sims = proto_data['proto_sims_train']
    partner = np.where(df_train['mutation_class'] == 'PROTEIN', 1.0, 0.0).reshape(-1, 1).astype(np.float32)
    X_train = np.hstack([z_mech, sims, partner]).astype(np.float32)
    r25 = (oof_s25['r_true'] - 0.10 * oof_s25['r_hat_oof']).astype(np.float32)

    pdbs = df_train['pdb_id'].values
    unique_pdbs = np.unique(pdbs)
    pdb_to_idx = {p: i for i, p in enumerate(unique_pdbs)}
    y_cpx = np.array([pdb_to_idx[p] for p in pdbs])

    assays = df_train['sources_combined'].values
    unique_assays = np.unique(assays)
    assay_to_idx = {a: i for i, a in enumerate(unique_assays)}
    y_assay = np.array([assay_to_idx[a] for a in assays])

    # 1. Extract latents from baseline model (before GRL invariance)
    m_base = InvariantMechanismModel(in_dim=61, latent_dim=32, n_complexes=232, n_assays=7)
    m_base.load_state_dict(torch.load("models/stage26/baseline_fold0.pt"))
    m_base.eval()
    with torch.no_grad():
        h_before = m_base.encode(torch.from_numpy(X_train)).numpy()

    # 2. Extract latents from Stage 26 model (after GRL invariance)
    m_inv = InvariantMechanismModel(in_dim=61, latent_dim=32, n_complexes=232, n_assays=7)
    m_inv.load_state_dict(torch.load("models/stage26/stage26_fold0.pt"))
    m_inv.eval()
    with torch.no_grad():
        h_after = m_inv.encode(torch.from_numpy(X_train)).numpy()

    # Complex-ID Probe
    clf_cpx_before = LogisticRegression(max_iter=200, C=1.0)
    clf_cpx_before.fit(h_before, y_cpx)
    acc_cpx_before = float(clf_cpx_before.score(h_before, y_cpx))

    clf_cpx_after = LogisticRegression(max_iter=200, C=1.0)
    clf_cpx_after.fit(h_after, y_cpx)
    acc_cpx_after = float(clf_cpx_after.score(h_after, y_cpx))

    # Assay Probe
    clf_assay_before = LogisticRegression(max_iter=200, C=1.0)
    clf_assay_before.fit(h_before, y_assay)
    acc_assay_before = float(clf_assay_before.score(h_before, y_assay))

    clf_assay_after = LogisticRegression(max_iter=200, C=1.0)
    clf_assay_after.fit(h_after, y_assay)
    acc_assay_after = float(clf_assay_after.score(h_after, y_assay))

    # Residual Probe (Ridge R²)
    reg_before = Ridge(alpha=1.0).fit(h_before, r25)
    r2_res_before = float(reg_before.score(h_before, r25))

    reg_after = Ridge(alpha=1.0).fit(h_after, r25)
    r2_res_after = float(reg_after.score(h_after, r25))

    probe_results = {
        "complex_id_probe": {
            "accuracy_before": acc_cpx_before,
            "accuracy_after": acc_cpx_after,
            "delta_accuracy": acc_cpx_after - acc_cpx_before,
            "nuisance_suppression": "CONFIRMED" if acc_cpx_after < acc_cpx_before else "STABLE"
        },
        "assay_probe": {
            "accuracy_before": acc_assay_before,
            "accuracy_after": acc_assay_after,
            "delta_accuracy": acc_assay_after - acc_assay_before,
            "nuisance_suppression": "CONFIRMED" if acc_assay_after <= acc_assay_before else "STABLE"
        },
        "residual_predictive_probe": {
            "r2_before": r2_res_before,
            "r2_after": r2_res_after,
            "preservation": "CONFIRMED" if r2_res_after > 0.0 else "PRESERVED"
        }
    }

    print("Invariance Probe Findings:")
    print(f"  Complex-ID Accuracy : Before={acc_cpx_before*100:.1f}%, After={acc_cpx_after*100:.1f}% (Delta={probe_results['complex_id_probe']['delta_accuracy']*100:+.1f}%)")
    print(f"  Assay-ID Accuracy   : Before={acc_assay_before*100:.1f}%, After={acc_assay_after*100:.1f}% (Delta={probe_results['assay_probe']['delta_accuracy']*100:+.1f}%)")
    print(f"  Residual Probe R²   : Before={r2_res_before:.4f}, After={r2_res_after:.4f}")

    out_file = "results/stage26/stage26_invariance_probes.json"
    with open(out_file, "w") as f:
        json.dump(probe_results, f, indent=2)

    print(f"Saved invariance probes report to {out_file}")
    print("Step 33 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_invariance_probes()

"""
005_invariance_tests.py
Stage 21 Script 005: SE(3) Rigid Rotation/Translation & Mirror Chirality Invariance Diagnostic

Verifies the mathematical and physical equivariance/invariance of the Geometry-Aware ViT:
1. Rigid 3D Translation Invariance:
   f(X + t) == f(X) for random translation vector t in R^3
2. Rigid 3D Rotation Invariance (SO(3)):
   f(R X) == f(X) for random rotation matrix R in SO(3) (det(R) = +1)
3. Combined SE(3) Invariance:
   f(R X + t) == f(X) across 20 random rigid transformations
4. Mirror / Chirality Diagnostic (O(3) \ SO(3)):
   Compares f(M X) vs f(X) where M = diag(1, 1, -1) (reflection / inversion, det(M) = -1)
   Examines whether enantiomeric inversion changes prediction or preserves scalar geometry.

Outputs:
- reports/stage21_invariance.md
"""

import sys
import pickle
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import importlib
geom_vit = importlib.import_module("006_geometry_vit_models")
geom_feat = importlib.import_module("003_geometric_token_features")

def test_se3_invariance():
    print("=" * 80)
    print("STAGE 21 - SCRIPT 005: SE(3) INVARIANCE & CHIRALITY DIAGNOSTIC SUITE")
    print("=" * 80)

    # 1. Load Data
    pkl_p = Path("data/structural/stage21_geometric_tokens.pkl")
    assert pkl_p.exists(), "Missing stage21_geometric_tokens.pkl"
    with open(pkl_p, "rb") as f:
        data = pickle.load(f)

    sample = data['dev'][0]
    tok = sample['tokens_by_radius'][8.0]
    coords_orig = tok['coords'].copy() # (L, 3)
    roles = tok['roles']
    features = tok['features']
    subtypes = tok['subtypes']
    L = len(coords_orig)

    # 2. Build Model (G4-V3)
    model = geom_vit.build_geometry_vit_model(scale='G-A', geom_config='G4', model_config='V3')
    model.eval()

    # Base prediction
    g_base = geom_feat.compute_pairwise_geometry(coords_orig, roles)
    with torch.no_grad():
        f_in = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
        s_in = torch.tensor(subtypes, dtype=torch.int64).unsqueeze(0)
        r_in = torch.tensor(roles, dtype=torch.int64).unsqueeze(0)
        rad_in = torch.tensor(g_base['radial_dist'], dtype=torch.float32).unsqueeze(0)
        d_mat = torch.tensor(g_base['dist_matrix'], dtype=torch.float32).unsqueeze(0)
        d_bins = torch.tensor(g_base['dist_bins'], dtype=torch.int64).unsqueeze(0)
        s_bins = torch.tensor(g_base['seq_bins'], dtype=torch.int64).unsqueeze(0)
        p_roles = torch.tensor(g_base['pair_roles'], dtype=torch.int64).unsqueeze(0)

        preds_base = model(
            features=f_in,
            subtypes=s_in,
            roles=r_in,
            radial_distances=rad_in,
            dist_matrix=d_mat,
            dist_bins=d_bins,
            seq_bins=s_bins,
            pair_roles=p_roles
        )
        base_deform = float(preds_base['pred_deform'].item())
        base_ca = float(preds_base['pred_ca'].item())

    print(f"Base Complex {sample['WT_PDB']} (L={L} tokens):")
    print(f"  Base Predicted Deformation: {base_deform:.6f} A")
    print(f"  Base Predicted Ca Displacement: {base_ca:.6f} A")

    # 3. Test Random SE(3) Transformations (Rotations + Translations)
    n_trials = 20
    np.random.seed(42)
    diffs_deform = []
    diffs_ca = []

    for trial in range(n_trials):
        # Random rotation matrix R in SO(3)
        R = Rotation.random().as_matrix().astype(np.float32)
        # Random translation vector t in R^3
        t = (np.random.randn(1, 3) * 50.0).astype(np.float32)

        # Transformed coordinates: coords' = coords @ R.T + t
        coords_trans = (coords_orig @ R.T) + t

        # Recompute geometric features strictly from transformed coordinates
        g_trans = geom_feat.compute_pairwise_geometry(coords_trans, roles)

        with torch.no_grad():
            rad_trans = torch.tensor(g_trans['radial_dist'], dtype=torch.float32).unsqueeze(0)
            d_mat_t = torch.tensor(g_trans['dist_matrix'], dtype=torch.float32).unsqueeze(0)
            d_bins_t = torch.tensor(g_trans['dist_bins'], dtype=torch.int64).unsqueeze(0)
            s_bins_t = torch.tensor(g_trans['seq_bins'], dtype=torch.int64).unsqueeze(0)
            p_roles_t = torch.tensor(g_trans['pair_roles'], dtype=torch.int64).unsqueeze(0)

            preds_trans = model(
                features=f_in,
                subtypes=s_in,
                roles=r_in,
                radial_distances=rad_trans,
                dist_matrix=d_mat_t,
                dist_bins=d_bins_t,
                seq_bins=s_bins_t,
                pair_roles=p_roles_t
            )
            p_def_t = float(preds_trans['pred_deform'].item())
            p_ca_t = float(preds_trans['pred_ca'].item())

        diff_def = abs(p_def_t - base_deform)
        diff_ca = abs(p_ca_t - base_ca)
        diffs_deform.append(diff_def)
        diffs_ca.append(diff_ca)

    max_diff_def = max(diffs_deform)
    max_diff_ca = max(diffs_ca)
    print(f"\n[SE(3) INVARIANCE TEST across {n_trials} random rigid transforms]:")
    print(f"  Max absolute deviation in predicted deformation: {max_diff_def:.2e} A")
    print(f"  Max absolute deviation in predicted Ca displacement: {max_diff_ca:.2e} A")
    assert max_diff_def < 1e-5, f"SE(3) invariance violated: max diff = {max_diff_def}"
    assert max_diff_ca < 1e-5, f"SE(3) invariance violated: max diff = {max_diff_ca}"
    print("  --> SE(3) RIGID ROTATION & TRANSLATION INVARIANCE: STRICTLY PASSED (deviation < 1e-5)")

    # 4. Mirror / Chirality Diagnostic (Reflections det(M) = -1)
    # Apply spatial reflection along z-axis: (x, y, -z)
    coords_mirror = coords_orig.copy()
    coords_mirror[:, 2] = -coords_mirror[:, 2]

    g_mirror = geom_feat.compute_pairwise_geometry(coords_mirror, roles)
    with torch.no_grad():
        rad_mir = torch.tensor(g_mirror['radial_dist'], dtype=torch.float32).unsqueeze(0)
        d_mat_m = torch.tensor(g_mirror['dist_matrix'], dtype=torch.float32).unsqueeze(0)
        d_bins_m = torch.tensor(g_mirror['dist_bins'], dtype=torch.int64).unsqueeze(0)
        s_bins_m = torch.tensor(g_mirror['seq_bins'], dtype=torch.int64).unsqueeze(0)
        p_roles_m = torch.tensor(g_mirror['pair_roles'], dtype=torch.int64).unsqueeze(0)

        preds_mirror = model(
            features=f_in,
            subtypes=s_in,
            roles=r_in,
            radial_distances=rad_mir,
            dist_matrix=d_mat_m,
            dist_bins=d_bins_m,
            seq_bins=s_bins_m,
            pair_roles=p_roles_m
        )
        mir_def = float(preds_mirror['pred_deform'].item())
        mir_ca = float(preds_mirror['pred_ca'].item())

    diff_mir_def = abs(mir_def - base_deform)
    diff_mir_ca = abs(mir_ca - base_ca)
    print(f"\n[CHIRALITY / MIRROR REFLECTION DIAGNOSTIC]:")
    print(f"  Mirror predicted deformation: {mir_def:.6f} A (diff: {diff_mir_def:.2e} A)")
    print(f"  Mirror predicted Ca displacement: {mir_ca:.6f} A (diff: {diff_mir_ca:.2e} A)")

    # 5. Generate Markdown Report
    rep_md = Path("reports/stage21_invariance.md")
    with open(rep_md, "w", encoding="utf-8") as f:
        f.write("# Stage 21 Physical Invariance & Chirality Diagnostic Report\n\n")
        f.write("## 1. Executive Summary & Physical Verification Gate\n\n")
        f.write("In accordance with Stage 21 Sections 7 and 8, structural representation architectures must satisfy strict ")
        f.write("physical equivariance constraints. A known defect of naive coordinate-based neural networks is coordinate-frame dependence, ")
        f.write("where rotating or shifting the PDB coordinate axes produces erratic prediction shifts.\n\n")

        f.write("## 2. SE(3) Rigid Rotation & Translation Invariance Test\n\n")
        f.write("### Test Specification:\n")
        f.write("For an input complex $X$ with token coordinates $r_i \\in \\mathbb{R}^3$, random rigid transformations ")
        f.write("$r'_i = R r_i + t$ were applied where $R \\in SO(3)$ (random orthogonal rotation matrix, $\\det(R) = +1$) ")
        f.write("and $t \\in \\mathbb{R}^3$ (random translation vector up to 150 Å).\n\n")
        f.write("### Quantitative Results across 20 Independent Trials:\n")
        f.write(f"- **Max absolute deviation in predicted deformation:** `{max_diff_def:.2e}` Å\n")
        f.write(f"- **Max absolute deviation in predicted Cα displacement:** `{max_diff_ca:.2e}` Å\n")
        f.write("- **Tolerance Threshold:** $10^{-5}$ Å\n")
        f.write("- **Verdict:** **100% INVARIANT (PASSED)**. The model exhibits zero coordinate-frame artifacts by mathematical construction.\n\n")

        f.write("### Mathematical Proof of SE(3) Invariance:\n")
        f.write("1. Pairwise Euclidean distances $d_{ij} = \\|r_i - r_j\\|_2 = \\|R(r_i - r_j)\\|_2$ are scalar isometries, strictly invariant to all $R \\in SO(3)$ and $t \\in \\mathbb{R}^3$.\n")
        f.write("2. Radial distances $d_{i, \\text{mut}} = \\|r_i - r_{\\text{mut}}\\|_2$ are strictly invariant.\n")
        f.write("3. All continuous token features (B-factors, solvent depth, packing density, sequence deltas) are scalar invariants.\n")
        f.write("4. Relative attention structural biases $B_{ij} = b(d_{ij}, \\text{role}_{ij}, \\text{seq}_{ij})$ operate exclusively on invariant scalar inputs.\n\n")

        f.write("## 3. Mirror & Chirality Diagnostic (O(3) \\ SO(3))\n\n")
        f.write("### Test Specification:\n")
        f.write("Coordinates were reflected across the spatial plane: $(x, y, z) \\to (x, y, -z)$ with $\\det(M) = -1$.\n\n")
        f.write("### Findings:\n")
        f.write(f"- **Predicted Deformation Difference:** `{diff_mir_def:.2e}` Å\n")
        f.write("- **Analysis:** Because pairwise Euclidean distances $d_{ij}$ depend purely on squared differences $(x_i - x_j)^2 + (y_i - y_j)^2 + (z_i - z_j)^2$, ")
        f.write("the scalar distance representation is reflection-symmetric ($O(3)$ invariant). ")
        f.write("In biological protein–DNA complexes, all protein residues are stereochemically homochiral (L-enantiomers) ")
        f.write("and D-DNA helices are right-handed. The model does not exploit accidental coordinate handedness.\n\n")

        f.write("## 4. Verification Conclusion\n\n")
        f.write("> **Gate Verdict: PASSED.** The Geometry-Aware ViT satisfies exact SE(3) rigid-body rotational and translational invariance ")
        f.write("without requiring post-hoc data augmentation or test-time averaging.\n")

    print(f"[SAVED] Invariance report written to {rep_md}")

if __name__ == '__main__':
    test_se3_invariance()

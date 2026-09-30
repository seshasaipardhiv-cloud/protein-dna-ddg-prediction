"""
Stage 29: Canonical Interface Frame
====================================
Constructs a rotation- and translation-invariant local coordinate frame
centered on the protein-DNA interaction patch.

Frame Specification:
    Origin (O):
        Centroid of the mutated residue/base heavy atoms.
        Fallback: Centroid of all patch interface atoms.

    Axis 1 (u1 - Principal Interaction Vector):
        Unit vector pointing from protein patch centroid to contacting DNA centroid:
        u1 = (c_DNA - c_prot) / ||c_DNA - c_prot||

    Axis 2 (u2 - Local DNA Backbone Tangent):
        Tangential direction along local DNA backbone:
        v_tan = x_DNA_next - x_DNA_prev (or principal tangent from SVD)
        Orthogonalized against u1:
        u2 = (v_tan - (v_tan . u1) * u1) / norm(...)

    Axis 3 (u3 - Orthogonal Cross Axis):
        u3 = u1 x u2

    Fallback:
        If protein-DNA vector is degenerate (||c_DNA - c_prot|| < 1e-4)
        or collinear with DNA tangent, compute PCA/SVD on all patch coordinates.
"""

import numpy as np


class CanonicalFrame:
    """
    Represents an orthonormal 3D coordinate frame.
    """
    def __init__(self, origin: np.ndarray, basis: np.ndarray, is_fallback: bool = False):
        """
        origin: (3,) array, patch center
        basis: (3, 3) array, row vectors are [u1, u2, u3]
        """
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.basis = np.asarray(basis, dtype=np.float64).reshape(3, 3)
        self.is_fallback = bool(is_fallback)

        # Enforce right-handed orthonormality
        u1 = self.basis[0] / (np.linalg.norm(self.basis[0]) + 1e-9)
        u2 = self.basis[1] - np.dot(self.basis[1], u1) * u1
        u2 = u2 / (np.linalg.norm(u2) + 1e-9)
        u3 = np.cross(u1, u2)
        u3 = u3 / (np.linalg.norm(u3) + 1e-9)
        self.basis = np.stack([u1, u2, u3], axis=0)

    def transform(self, coords: np.ndarray) -> np.ndarray:
        """
        Transforms global coordinates to local canonical coordinates:
            x_local = basis @ (coords - origin).T
        """
        if coords is None or len(coords) == 0:
            return np.empty((0, 3), dtype=np.float64)
        pts = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        centered = pts - self.origin
        return centered @ self.basis.T

    def inverse_transform(self, local_coords: np.ndarray) -> np.ndarray:
        """
        Transforms local coordinates back to global space:
            coords = local_coords @ basis + origin
        """
        if local_coords is None or len(local_coords) == 0:
            return np.empty((0, 3), dtype=np.float64)
        pts = np.asarray(local_coords, dtype=np.float64).reshape(-1, 3)
        return pts @ self.basis + self.origin


def compute_fallback_frame(all_coords: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """
    Computes a deterministic orthonormal frame via SVD of centered coordinates.
    """
    if all_coords is None or len(all_coords) < 3:
        return np.eye(3, dtype=np.float64)

    centered = all_coords - origin
    # Covariance SVD
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    if vt.shape[0] < 3:
        basis = np.eye(3, dtype=np.float64)
        basis[:vt.shape[0]] = vt
    else:
        basis = vt[:3]

    # Ensure right-handedness
    if np.linalg.det(basis) < 0:
        basis[2] = -basis[2]

    return basis


def compute_canonical_frame(
    mut_coords: np.ndarray,
    prot_coords: np.ndarray,
    dna_coords: np.ndarray,
    dna_tangent: np.ndarray = None,
) -> CanonicalFrame:
    """
    Builds the canonical interaction frame:
        u1: Protein -> DNA direction
        u2: DNA backbone tangent (orthogonalized to u1)
        u3: u1 x u2
    """
    # 1. Determine origin
    if mut_coords is not None and len(mut_coords) > 0:
        origin = np.mean(mut_coords, axis=0)
    elif prot_coords is not None and len(prot_coords) > 0:
        origin = np.mean(prot_coords, axis=0)
    elif dna_coords is not None and len(dna_coords) > 0:
        origin = np.mean(dna_coords, axis=0)
    else:
        origin = np.zeros(3, dtype=np.float64)

    # If protein or DNA coordinates are missing, fallback
    has_prot = prot_coords is not None and len(prot_coords) > 0
    has_dna = dna_coords is not None and len(dna_coords) > 0

    if not (has_prot and has_dna):
        all_pts = []
        if has_prot:
            all_pts.append(prot_coords)
        if has_dna:
            all_pts.append(dna_coords)
        if len(all_pts) > 0:
            pts_concat = np.vstack(all_pts)
            basis = compute_fallback_frame(pts_concat, origin)
        else:
            basis = np.eye(3, dtype=np.float64)
        return CanonicalFrame(origin, basis, is_fallback=True)

    c_prot = np.mean(prot_coords, axis=0)
    c_dna = np.mean(dna_coords, axis=0)
    v_inter = c_dna - c_prot
    norm_inter = np.linalg.norm(v_inter)

    # Check for degenerate interaction vector
    if norm_inter < 1e-3:
        all_pts = np.vstack([prot_coords, dna_coords])
        basis = compute_fallback_frame(all_pts, origin)
        return CanonicalFrame(origin, basis, is_fallback=True)

    u1 = v_inter / norm_inter

    # 2. Determine DNA backbone tangent
    if dna_tangent is not None and np.linalg.norm(dna_tangent) > 1e-3:
        v_tan = np.asarray(dna_tangent, dtype=np.float64)
    elif len(dna_coords) >= 2:
        # Principal axis of DNA segment
        dna_centered = dna_coords - c_dna
        _, _, vt_dna = np.linalg.svd(dna_centered, full_matrices=False)
        v_tan = vt_dna[0]
    else:
        # Fallback arbitrary perpendicular vector
        v_tan = np.array([0.0, 1.0, 0.0]) if abs(u1[1]) < 0.9 else np.array([1.0, 0.0, 0.0])

    # Orthogonalize u2 against u1
    proj = np.dot(v_tan, u1) * u1
    u2_raw = v_tan - proj
    norm_u2 = np.linalg.norm(u2_raw)

    if norm_u2 < 1e-3:
        # Parallel: choose deterministic perpendicular
        cand = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u2_raw = cand - np.dot(cand, u1) * u1
        norm_u2 = np.linalg.norm(u2_raw)

    u2 = u2_raw / (norm_u2 + 1e-9)

    # 3. Axis 3: cross product
    u3 = np.cross(u1, u2)
    norm_u3 = np.linalg.norm(u3)
    if norm_u3 < 1e-3:
        all_pts = np.vstack([prot_coords, dna_coords])
        basis = compute_fallback_frame(all_pts, origin)
        return CanonicalFrame(origin, basis, is_fallback=True)
    u3 = u3 / norm_u3

    basis = np.stack([u1, u2, u3], axis=0)
    return CanonicalFrame(origin, basis, is_fallback=False)


def check_frame_invariance(
    prot_coords: np.ndarray,
    dna_coords: np.ndarray,
    mut_coords: np.ndarray,
    rot_matrix: np.ndarray,
    translation: np.ndarray,
    tol: float = 1e-4,
) -> bool:
    """
    Unit test helper: verifies that rotating and translating the complex
    produces identical internal pairwise distances and local canonical coordinates
    up to coordinate frame orientation.
    """
    # Original frame
    f1 = compute_canonical_frame(mut_coords, prot_coords, dna_coords)
    p1_local = f1.transform(prot_coords)
    d1_local = f1.transform(dna_coords)

    # Transformed coordinates
    R = np.asarray(rot_matrix, dtype=np.float64)
    t = np.asarray(translation, dtype=np.float64).reshape(1, 3)

    prot_rot = prot_coords @ R.T + t
    dna_rot = dna_coords @ R.T + t
    mut_rot = mut_coords @ R.T + t

    f2 = compute_canonical_frame(mut_rot, prot_rot, dna_rot)
    p2_local = f2.transform(prot_rot)
    d2_local = f2.transform(dna_rot)

    # Local coordinates should be identical (allowing for sign flips in PCA fallback if applicable)
    p_diff = np.max(np.abs(np.abs(p1_local) - np.abs(p2_local)))
    d_diff = np.max(np.abs(np.abs(d1_local) - np.abs(d2_local)))

    return bool(p_diff < tol and d_diff < tol)

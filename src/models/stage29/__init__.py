"""
Stage 29: Protein-DNA Interaction Patch Atlas & Mutation-Effect Transfer
========================================================================
Public API
"""

from .canonical_frame import CanonicalFrame, compute_canonical_frame, check_frame_invariance
from .patch_extractor import (
    RADII,
    AtomRecord,
    InteractionPatch,
    extract_multiscale_patches,
    parse_pdb_full,
)
from .patch_signature import (
    PatchSignature,
    build_patch_signature,
    build_protein_patch_signature,
    build_dna_patch_signature,
    build_cross_partner_signature,
    build_mutation_chemistry_delta,
    get_aa_physicochemistry,
    get_dna_properties,
)
from .motif_atlas import (
    AtlasEntry,
    InteractionMotifAtlas,
    compute_motif_hash,
)
from .similarity import (
    compute_geometric_distance,
    compute_contact_topology_distance,
    compute_protein_chemistry_distance,
    compute_dna_similarity_distance,
    compute_combined_patch_distance,
    batch_compute_distances,
    distances_to_weights,
)
from .retrieval import (
    RetrievalResult,
    retrieve_top_k_analogues,
)
from .uncertainty import (
    compute_retrieval_uncertainty,
)
from .novelty import (
    NoveltyCalibrator,
)
from .fusion import (
    FusionModel,
    fit_linear_fusion,
)
from .inference import (
    SST_BENCHMARK,
    S26_CHAMPION_R2,
    S26_CHAMPION_SSE,
    S26_CHAMPION_R,
    S26_CHAMPION_MAE,
    S26_CHAMPION_RMSE,
    compute_metrics,
    evaluate_stage29_safety_gate,
)

__all__ = [
    'CanonicalFrame',
    'compute_canonical_frame',
    'check_frame_invariance',
    'RADII',
    'AtomRecord',
    'InteractionPatch',
    'extract_multiscale_patches',
    'parse_pdb_full',
    'PatchSignature',
    'build_patch_signature',
    'build_protein_patch_signature',
    'build_dna_patch_signature',
    'build_cross_partner_signature',
    'build_mutation_chemistry_delta',
    'get_aa_physicochemistry',
    'get_dna_properties',
    'AtlasEntry',
    'InteractionMotifAtlas',
    'compute_motif_hash',
    'compute_geometric_distance',
    'compute_contact_topology_distance',
    'compute_protein_chemistry_distance',
    'compute_dna_similarity_distance',
    'compute_combined_patch_distance',
    'batch_compute_distances',
    'distances_to_weights',
    'RetrievalResult',
    'retrieve_top_k_analogues',
    'compute_retrieval_uncertainty',
    'NoveltyCalibrator',
    'FusionModel',
    'fit_linear_fusion',
    'SST_BENCHMARK',
    'S26_CHAMPION_R2',
    'S26_CHAMPION_SSE',
    'S26_CHAMPION_R',
    'S26_CHAMPION_MAE',
    'S26_CHAMPION_RMSE',
    'compute_metrics',
    'evaluate_stage29_safety_gate',
]

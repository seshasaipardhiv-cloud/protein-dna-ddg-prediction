"""
Stage 28 — Package Initialization
Recognition Energy Field + Mutation-to-Recognition Code + Base/Shape Coupling
"""

from src.models.stage28.recognition_field import (
    LowRankInteraction,
    ContactAttention,
    BaseReadoutField,
    ShapeReadoutField,
    ContextField,
    RecognitionEnergyField,
    Stage28SafetyGate,
)
from src.models.stage28.protein_encoder import (
    ProteinBranchEncoder,
    extract_protein_features,
    extract_esm_features,
    extract_geo_features,
    extract_wt_aa_phys,
    extract_mut_aa_phys,
    aa_to_onehot,
    aa_to_phys_tensor,
    PROTEIN_FEATURE_COLS,
    N_PROTEIN_FEATURES,
    N_ESM,
    N_GEO,
    GEO_COLS,
)
from src.models.stage28.dna_encoder import (
    DNABranchEncoder,
    extract_dna_shape_features,
    extract_dna_context_features,
    extract_dna_base_encoding,
    DNA_BASE_TOTAL_DIM,
    N_DNA_SHAPE,
    N_DNA_CTX,
    DNA_SHAPE_COLS,
    DNA_CTX_COLS,
)
from src.models.stage28.inference import (
    Stage28FeatureBundle,
    Stage28FeatureScaler,
    Stage28Model,
    extract_features,
    train_single_fold,
    predict_from_bundle,
)
from src.models.stage28.negative_controls import (
    generate_control_predictions,
    evaluate_controls,
    generate_random_shape_features,
    swap_wt_mut_labels,
)
from src.models.stage28.statistical_testing import (
    compute_metrics,
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_protein_dna_subgroups,
    compute_error_concentration,
)

__all__ = [
    # Recognition field
    'LowRankInteraction',
    'ContactAttention',
    'BaseReadoutField',
    'ShapeReadoutField',
    'ContextField',
    'RecognitionEnergyField',
    'Stage28SafetyGate',
    # Protein encoder
    'ProteinBranchEncoder',
    'extract_protein_features',
    'extract_esm_features',
    'extract_geo_features',
    'extract_wt_aa_phys',
    'extract_mut_aa_phys',
    'aa_to_onehot',
    'aa_to_phys_tensor',
    'PROTEIN_FEATURE_COLS',
    'N_PROTEIN_FEATURES',
    'N_ESM',
    'N_GEO',
    'GEO_COLS',
    # DNA encoder
    'DNABranchEncoder',
    'extract_dna_shape_features',
    'extract_dna_context_features',
    'extract_dna_base_encoding',
    'DNA_BASE_TOTAL_DIM',
    'N_DNA_SHAPE',
    'N_DNA_CTX',
    'DNA_SHAPE_COLS',
    'DNA_CTX_COLS',
    # Inference
    'Stage28FeatureBundle',
    'Stage28FeatureScaler',
    'Stage28Model',
    'extract_features',
    'train_single_fold',
    'predict_from_bundle',
    # Negative controls
    'generate_control_predictions',
    'evaluate_controls',
    'generate_random_shape_features',
    'swap_wt_mut_labels',
    # Statistics
    'compute_metrics',
    'run_paired_bootstrap',
    'run_permutation_test',
    'run_complex_level_analysis',
    'compute_protein_dna_subgroups',
    'compute_error_concentration',
]

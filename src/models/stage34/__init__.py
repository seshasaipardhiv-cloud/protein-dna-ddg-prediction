"""
Stage 34: PDA-MutPred / mmCSM-NA Inspired Interface-Physics Feature Bank
========================================================================
Public API exports.
"""

from .mutation_features import (
    compute_amino_acid_delta,
    compute_mutation_features_batch,
    get_blosum62_score,
    KYTE_DOOLITTLE,
    GRANTHAM_POLARITY,
    RESIDUE_VOLUME,
    FORMAL_CHARGE,
    ISOELECTRIC_POINT,
    MOLECULAR_WEIGHT,
    CHOU_FASMAN_HELIX,
    CHOU_FASMAN_SHEET,
    BLOSUM62,
)

from .dna_features import (
    clean_base,
    is_purine,
    is_transition,
    compute_dna_base_delta,
    compute_dna_features_batch,
    DNA_SHAPE_AVERAGES,
)

from .contact_features import (
    extract_contact_features,
    extract_contact_features_batch,
    CONTACT_COLUMNS,
)

from .hbond_features import (
    compute_hbond_features,
    compute_hbond_features_batch,
    SC_DONORS,
    SC_ACCEPTORS,
)

from .network_features import (
    compute_network_features,
    compute_network_features_batch,
)

from .stability_features import (
    compute_stability_features,
    compute_stability_features_batch,
)

from .dynamics_features import (
    compute_dynamics_features,
    compute_dynamics_features_batch,
)

from .graph_signature import (
    extract_shell_signature,
    extract_graph_signatures_batch,
)

from .reverse_augmentation import (
    augment_features_reverse,
    verify_fold_isolation,
)

from .pda_model import PDAMutPredModel
from .mcsm_model import MCSMNAModel
from .protein_specialist import ProteinSpecialistModel
from .dna_specialist import DNASpecialistModel
from .gating import SpecialistGatingModel
from .stacking import HybridStackingEnsemble

from .inference import (
    compute_metrics,
    evaluate_stage34_safety_gate,
    STAGE26_BASELINE,
)

__all__ = [
    'compute_amino_acid_delta',
    'compute_mutation_features_batch',
    'get_blosum62_score',
    'clean_base',
    'is_purine',
    'is_transition',
    'compute_dna_base_delta',
    'compute_dna_features_batch',
    'extract_contact_features',
    'extract_contact_features_batch',
    'compute_hbond_features',
    'compute_hbond_features_batch',
    'compute_network_features',
    'compute_network_features_batch',
    'compute_stability_features',
    'compute_stability_features_batch',
    'compute_dynamics_features',
    'compute_dynamics_features_batch',
    'extract_shell_signature',
    'extract_graph_signatures_batch',
    'augment_features_reverse',
    'verify_fold_isolation',
    'PDAMutPredModel',
    'MCSMNAModel',
    'ProteinSpecialistModel',
    'DNASpecialistModel',
    'SpecialistGatingModel',
    'HybridStackingEnsemble',
    'compute_metrics',
    'evaluate_stage34_safety_gate',
    'STAGE26_BASELINE',
]

# STAGE 6 PRE-FLIGHT AUDIT: INFORMATION BOUNDARY AND BENCHMARK FREEZE

## 1. Executive Summary
This audit establishes the frozen evaluation baseline and verifies the strict mathematical information boundary
governing the Machine Learning structural perturbation pipeline prior to any Stage 6 modeling.

## 2. Dataset and Partition Structure

| Split Partition | Sample Count | Experimental | Computational | Description |
| --- | --- | --- | --- | --- |
| `train_fold_0` | 392 | 0 | 392 | Development / training partition |
| `train_fold_1` | 204 | 0 | 204 | Development / training partition |
| `development_experimental_dev` | 152 | 152 | 0 | Development / training partition |
| `train_fold_2` | 126 | 0 | 126 | Development / training partition |
| `excluded_homology_to_test` | 89 | 0 | 89 | Development / training partition |
| `train_fold_3` | 70 | 0 | 70 | Development / training partition |
| `train_fold_4` | 69 | 0 | 69 | Development / training partition |
| `final_experimental_test` | 26 | 26 | 0 | Frozen held-out benchmark |

- **Total Samples**: 1128
- **Frozen Test Samples**: 26 (100% experimental, 0 computational)
- **Unseen Test Complexes**: 12 unique PDBs (1A73, 1AAY, 1CRX, 1OUQ, 1U0C, 1XNS, 2GIH, 2VS8, 3KXT, 3WTS, 3WTT, 6B0Q)
- **Homology Clustered (30% Seq Identity)**: Zero overlap between development and test clusters.

## 3. Strict Information Boundary Audit

### Allowed at Inference Time
- Wild-type (WT) 3D coordinate structure (PDB coordinates, atom positions, residue numbering)
- Wild-type secondary structure, solvent exposure (SASA), packing density, B-factors
- Mutation identity and chemistry deltas (ΔMW, ΔVolume, ΔCharge, ΔHydrophobicity, ΔFlexibility, ΔH-bond capacity)
- WT interface geometry (WT contacts, WT H-bonds, DNA groove dimensions, distance to DNA)
- Structural retrieval analogs drawn **strictly from training folds** (never from test complexes)

### Strictly Forbidden at Inference Time
- Experimental mutant (MUT) 3D coordinates
- Observed mutant contact maps, hydrogen bonds, or distances
- Observed mutant SASA or BSA
- Target-derived quantities or thresholded labels
- Any feature computed from MUT structure

## 4. Exact Target Definitions

| Target Identifier | Mathematical Definition | Physical Interpretation |
| --- | --- | --- |
| `TARGET_delta_contacts` | $N_\text{contacts}^\text{MUT} - N_\text{contacts}^\text{WT}$ | Net change in protein-DNA contacts (within 4.5 Å) |
| `TARGET_delta_hbonds` | $N_\text{hbonds}^\text{MUT} - N_\text{hbonds}^\text{WT}$ | Net change in intermolecular hydrogen bonds |
| `TARGET_contacts_lost` | Count of WT contacts broken in MUT | Interface contact disruption |
| `TARGET_contacts_gained` | Count of new contacts formed in MUT | De novo contact formation |
| `TARGET_ca_displacement` | $\|x_\text{CA}^\text{MUT} - x_\text{CA}^\text{WT}\|$ | Cα coordinate displacement after backbone superposition (Å) |
| `TARGET_local_rmsd` | Local backbone RMSD in 10 Å sphere | Local conformational rearrangement (Å) |
| `TARGET_global_bb_rmsd` | All-protein Cα RMSD after superposition | Global macromolecular movement (Å) |
| `TARGET_delta_major_groove_width` | $W_\text{major}^\text{MUT} - W_\text{major}^\text{WT}$ | DNA major groove width deformation (Å) |
| `TARGET_delta_minor_groove_width` | $W_\text{minor}^\text{MUT} - W_\text{minor}^\text{WT}$ | DNA minor groove width deformation (Å) |
| `TARGET_delta_sasa_complex` | $\text{SASA}^\text{MUT} - \text{SASA}^\text{WT}$ | Solvent accessible surface area change (Å²) |
| `TARGET_delta_bsa` | $\text{BSA}^\text{MUT} - \text{BSA}^\text{WT}$ | Buried surface area change upon binding (Å²) |

## 5. Frozen Benchmark Non-Contamination Guarantee
The $N = 26$ frozen experimental test set is strictly sequestered:
1. **Zero Normalization Leakage**: Feature scalers, imputers, and clusterers are fit exclusively on development folds.
2. **Zero Retrieval Leakage**: The retrieval index searches only training-fold complexes, explicitly excluding the query complex.
3. **Zero Hyperparameter Tuning**: Model hyperparameters and architectural decisions are selected strictly by 5-fold GroupKFold and Leave-One-Complex-Out (LOCO) CV on development data.
4. **Single Evaluation**: The frozen benchmark is evaluated exactly once at the conclusion of Stage 6.

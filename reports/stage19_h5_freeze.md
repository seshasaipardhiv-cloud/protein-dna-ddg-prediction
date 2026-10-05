# Stage 19 Frozen Model Specification: Champion H5

## 1. Freezing Declaration & Governance

Prior to initiating experimental dataset expansion and discovery of new observation candidates, the exact Stage 18 canonical champion **Model H5** is formally frozen.

- **Frozen Model ID:** `H5_Consolidated_Hybrid_Structural_Model`
- **Origin Commit:** `d85963fbc`
- **Inference Boundary:** Strictly Causal ($WT \text{ structure} + \text{mutation identity} \to \text{prediction}$). Zero mutant coordinates at inference.

## 2. Model Architecture & Branch Specifications

### 2.1 Geometry Branch
- **Target:** 8.0 Å local C-alpha internal deformation (`TARGET_internal_deformation_8A`).
- **Model:** `HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15, min_samples_leaf=10, random_state=42)`.
- **Features (76):** WT packing density (6, 8, 12 Å), residue depth, solvent exposure, DNA distances, B-factor proxy, concentric shell residue counts, and mutation chemical delta descriptors.

### 2.2 Edge Remodeling Branch
- **Targets:** Edge-level contact loss (`TARGET_y_loss`) and contact gain (`TARGET_y_gain`).
- **Models:** Independent `HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=20, class_weight='balanced', random_state=42)`.
- **Calibration:** Platt scaling via logistic regression on logit-transformed raw probabilities.

### 2.3 Hurdle Aggregation Branch
- **Stage A:** Probability of remodeling occurrence $P(|\Delta C| > 0)$.
- **Stage B:** Conditional size-normalized contact rate $\Delta C / N_{WT}$.
- **Consolidated Reconstruction:** $\Delta C = (0.25 \cdot \text{Rate}_{edge} + 0.75 \cdot \text{Rate}_{hurdle}) \times N_{WT}$.

### 2.4 Epistemic Uncertainty Procedure
- 10-member bagged ensemble with bootstrap pair resampling and perturbed seeds ($42 + 17b$).
- Outputs mean prediction $\mu$ and epistemic standard deviation $\sigma$.

## 3. Cryptographic Source Hashes

| File | SHA-256 Hash |
|:---|:---|
| `stage15_features.parquet` | `d15f53818d68a1f9ff6a2bed47803a2667f4e052651d21940d6d1baad89c9d4e` |
| `stage18_local_field_features.parquet` | `fceff00c3fa6a70513bd1cdfd4eb8ee9b2293d97e2f18cc66fdc75ce2ee88e5a` |
| `stage17_edge_dataset.parquet` | `35448b31e4b663e453f8680b57adeb5b452d265f63bd56a2eeef67857994ff28` |
| `stage15_splits.parquet` | `41386018cc0b458d69c3a5512d16f83601e90de4daf8055bfe54413a577a460f` |
| `STAGE16_REPAIRED_TARGETS.parquet` | `ce65d2b3871ecd09ef022c38deaa2c5f7ef59042580711e4d03535f8578a0be2` |

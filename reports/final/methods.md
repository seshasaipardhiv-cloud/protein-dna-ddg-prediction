# Methods: Structural Perturbation Prediction Pipeline & Experimental Design

**Document Version:** 1.0 (Stage 11 Frozen Release)  
**Parent Pipeline Scripts:** `scripts/structural/92_stage10_strict_benchmark.py`, `scripts/reproduce_final_results.py`  
**Frozen Test Manifest:** `data/structural/frozen_benchmark_manifest_stage10.csv` (SHA-256: `51db0fa2dd31`)  

---

## 1. Dataset Construction & Data Sources

The macromolecular dataset was compiled from experimentally solved high-resolution protein–DNA co-crystal structures deposited in the Worldwide Protein Data Bank (wwPDB).

### 1.1 Structural Inventory & Cohorts
- **Total Paired Structures:** 1,128 structure pairs across 21 unique wild-type (WT) macromolecular crystal structures.
- **Experimental Test Cohort (Benchmark A):** 26 single-point mutation events spanning 12 distinct WT protein–DNA crystal complexes (`1A73`, `1AAY`, `1CRX`, `1OUQ`, `1U0C`, `1XNS`, `2GIH`, `2VS8`, `3KXT`, `3WTS`, `3WTT`, `6B0Q`). Both WT and post-mutation mutant structures were determined experimentally by X-ray crystallography (resolution $\le 3.0\text{ \AA}$).
- **Clean Development Cohort:** 1,013 pairs composed of:
  1. *Experimental Development:* 152 single-point mutation pairs from disjoint WT complexes (`development_experimental_dev`).
  2. *Computational Training Folds:* 861 computationally modeled mutation structures partitioned across 5 cross-validation folds (`train_fold_0` through `train_fold_4`).
- **Quarantined Exclusion Cohort:** 89 computational pairs derived from homologous test complexes were identified in Stage 9 as potential sources of training leakage and permanently quarantined (`excluded_homology_to_test`). These 89 pairs are excluded from all active training folds and feature scalers.

---

## 2. Sequence Identity & Homology Audit Procedure

Pairwise global sequence alignments were conducted between all 16 test protein chains and all training candidate chains using Biopython (`Bio.pairwise2.align.globalms`) with parameters:
- Match score: $+2$
- Mismatch penalty: $-1$
- Gap open penalty: $-10$
- Gap extension penalty: $-0.5$

Sequence identity was computed as the fraction of identical residues normalized by the length of the shorter chain:
$$\text{Sequence Identity}(A, B) = \frac{N_{\text{identical}}}{\min(\text{len}(A), \text{len}(B))}$$

For each test chain, the maximum sequence identity across all candidate training chains was recorded. Chains were evaluated against three thresholds:
- $30\%$ threshold (Benchmark B: Strict Sequence-Unseen)
- $25\%$ threshold (Benchmark C: Ultra-Strict)
- $20\%$ threshold

### Results of the Audit:
- Minimum observed identity: **38.27%** (1A73 chains A/B $\to$ 6LQF chain A)
- Maximum observed identity: **98.68%** (1U0C chains A/B $\to$ 1G9Z chain A)
- Mean observed identity: **55.10%**
- **Passing chains (<30%): 0 / 16 (0.0%)**

---

## 3. Complex Grouping & Split Isolation

To prevent complex-level data leakage, splits were generated using connected component graph clustering on macromolecular complexes:
- Complexes sharing structural or sequence components were grouped into connected components (`component_id`).
- All 12 test PDBs form **9 completely isolated test components**.
- No test component overlaps with any training fold component.
- Graph-component separation ensures that wild-type test crystal structures and mutant structures derived from them are completely absent from training.

---

## 4. Ground-Truth Target Extraction

Ground-truth perturbation labels were computed by comparing experimental mutant structures against corresponding WT experimental structures. **Mutant structures were used strictly during offline target extraction; they are never accessible at inference time.**

### 4.1 Intermolecular Contacts ($\Delta\text{Contacts}$)
A contact edge is defined between any protein heavy atom and DNA heavy atom within $4.5\text{ \AA}$:
$$C_{\text{WT}} = \sum_{i \in \text{Prot}} \sum_{j \in \text{DNA}} \mathbb{I}(d_{ij}^{\text{WT}} \le 4.5\text{ \AA})$$
$$C_{\text{MUT}} = \sum_{i \in \text{Prot}} \sum_{j \in \text{DNA}} \mathbb{I}(d_{ij}^{\text{MUT}} \le 4.5\text{ \AA})$$
$$\Delta\text{Contacts} = C_{\text{WT}} - C_{\text{MUT}}$$
A negative $\Delta\text{Contacts}$ indicates a net loss of contacts upon mutation; a positive value indicates net contact gain.

### 4.2 Intermolecular Hydrogen Bonds ($\Delta\text{HBonds}$)
Hydrogen bonds were identified using geometric criteria:
- Donor-to-acceptor distance $\le 3.5\text{ \AA}$
- Donor–hydrogen–acceptor angle $\ge 120^\circ$
$$\Delta\text{HBonds} = H_{\text{WT}} - H_{\text{MUT}}$$

### 4.3 Edge-Level Contact Loss and Gain
Candidate contact edges were indexed across all residue–nucleotide pairs within $8.0\text{ \AA}$ in the WT complex.
- **Edge Contact-Loss:** $\mathbb{I}(d_{ij}^{\text{WT}} \le 4.5\text{ \AA} \land d_{ij}^{\text{MUT}} > 4.5\text{ \AA})$
- **Edge Contact-Gain:** $\mathbb{I}(d_{ij}^{\text{WT}} > 4.5\text{ \AA} \land d_{ij}^{\text{MUT}} \le 4.5\text{ \AA})$
Evaluated on 849 candidate interface edges in the frozen test set.

### 4.4 Internal Deformation ($\delta_{\text{int}}$ / C$\alpha$ Displacement)
Global Kabsch alignment of backbone C$\alpha$ atoms between WT and mutant structures:
$$\text{Displacement}_k = \|\mathbf{x}_k^{\text{MUT, aligned}} - \mathbf{x}_k^{\text{WT}}\|$$
Per-residue C$\alpha$ displacement (in \AA) is averaged across interface residues.

### 4.5 DNA Major Groove Width ($\Delta w_{\text{groove}}$)
Major groove width is measured between complementary sugar–phosphate backbone atoms across the DNA double helix at the mutation-adjacent base step:
$$\Delta w_{\text{groove}} = w_{\text{groove}}^{\text{MUT}} - w_{\text{groove}}^{\text{WT}}$$

### 4.6 Local Pairwise-Distance Perturbation Field ($\Delta d_{ij}$)
For interface atom pairs, signed distance perturbation is defined as:
$$\Delta d_{ij} = d_{ij}^{\text{MUT}} - d_{ij}^{\text{WT}}$$
and absolute magnitude perturbation as $|\Delta d_{ij}|$. Perturbations are binned into five spatial shells based on WT distance to the mutation site: $0\text{--}4\text{ \AA}$, $4\text{--}8\text{ \AA}$, $8\text{--}12\text{ \AA}$, $12\text{--}16\text{ \AA}$, and $>16\text{ \AA}$.

---

## 5. Input Feature Representation (WT-Only)

All predictive features are extracted exclusively from the WT crystal complex and mutation specification:
1. **Biochemical Mutation Features:** $\Delta\text{Volume}$, $\Delta\text{Charge}$, $\Delta\text{Hydrophobicity}$, $\Delta\text{Polarity}$, and $\Delta\text{Molecular Weight}$.
2. **Interface Proximity:** Minimum distance from mutation site to DNA ($d_{\text{min, DNA}}$) and interface binary indicator ($\mathbb{I}(d_{\text{min, DNA}} \le 4.5\text{ \AA})$).
3. **Oligomeric Context:** Number of unique chains in complex, oligomer indicator ($\mathbb{I}(\text{chains} > 1)$), total contacts per chain, and total hydrogen bonds per chain.
4. **Interface Packing Density:** Total WT contacts divided by distance-to-DNA proxy, and compact interface indicator ($\mathbb{I}(\text{contacts} \ge \text{median})$).
5. **Local Contact Fraction:** Ratio of mutation-site contacts to total interface contacts.

Features were scaled using `StandardScaler` fitted strictly on the clean development cohort ($N=1,013$).

---

## 6. Model Architectures & Training Procedures

### 6.1 Two-Stage Edge Hurdle Classifier (Contact Remodeling)
Edge classification models the two-stage conditional process of contact alteration:
1. **Stage 1 (Probability of Edge Alteration):** A balanced Random Forest classifier ($n=100$, max depth $=6$) predicts whether any contact transition occurs:
   $$P(\text{Change}) = P(\text{Loss} \cup \text{Gain})$$
2. **Stage 2 (Directional Transition):** A balanced Logistic Regression classifier ($C=1.0$, max iter $=500$) trained conditionally on changed edges predicts the direction (loss vs. gain):
   $$P(\text{Loss} \mid \text{Change})$$
3. **Combined Edge Probabilities:**
   $$P(\text{Contact-Loss}) = P(\text{Change}) \cdot P(\text{Loss} \mid \text{Change})$$
   $$P(\text{Contact-Gain}) = P(\text{Change}) \cdot [1 - P(\text{Loss} \mid \text{Change})]$$

### 6.2 Robust Regression for Continuous Targets
To protect against severe outlier residuals from massive oligomers (e.g., `1OUQ`), models employ Huber loss ($\epsilon = 1.35$, $\alpha = 5.0$):
$$L_\epsilon(r) = \begin{cases} \frac{1}{2} r^2 & \text{for } |r| \le \epsilon \\ \epsilon (|r| - \frac{1}{2}\epsilon) & \text{otherwise} \end{cases}$$
- **Normalized Multi-Task Modeling:** For $\Delta\text{Contacts}$ and $\Delta\text{HBonds}$, models predict normalized rates $\Delta C / (C_{\text{WT}} + 1)$, re-scaled by $C_{\text{WT}} + 1$ at inference.
- **Specialist Routing:** Interface-resident mutations and distal mutations are routed through specialized sub-estimators.
- **Stage 10 Champion Ensemble (B9):** A weighted combination of normalized multi-task (0.4), local geometric field (0.3), and specialist router (0.3).

### 6.3 Clean Nearest-Neighbor Retrieval
A non-parametric baseline queries the clean development cohort using standardized biochemical and spatial descriptors, returning the label of the nearest non-identical PDB complex ($k=1$ with Euclidean distance).

---

## 7. Multi-Channel Uncertainty Calibration

Prediction uncertainty is quantified via two complementary signals:
1. **Ensemble Disagreement:** The absolute discrepancy between normalized multi-task predictions and specialist routed predictions:
   $$\sigma_{\text{ens}} = |y_{\text{norm}} - y_{\text{spec}}|$$
2. **Cross-Validation Variance:** Standard deviation across 5 GroupKFold cross-validation models:
   $$\sigma_{\text{cv}} = \sqrt{\frac{1}{5}\sum_{k=1}^5 (y_k - \bar{y})^2}$$
3. **Combined Metric:** $u = \sigma_{\text{ens}} + 0.1 \cdot \sigma_{\text{cv}}$.

---

## 8. Statistical Bootstrap & Evaluation Protocol

- **Rank Correlation:** Spearman rank correlation ($r_s$) computed with two-tailed significance.
- **Error Metrics:** Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).
- **Classification Metrics:** Area Under the Receiver Operating Characteristic (AUROC) and Brier calibration score.
- **Bootstrap Confidence Intervals:** 95% confidence intervals estimated via 2,000 empirical bootstrap iterations (percentile method: 2.5th and 97.5th percentiles).
- **Metric Verification:** Every reported number, delta, and CI is verified programmatically via [`scripts/structural/92_stage10_metric_report_validator.py`](file:///a:/project/scripts/structural/92_stage10_metric_report_validator.py).

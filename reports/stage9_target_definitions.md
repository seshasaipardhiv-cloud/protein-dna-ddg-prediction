# Stage 9 Structural Target & Metric Definitions

## Overview

This report provides the mathematical definitions, coordinate alignment protocols, and evaluation metrics for all structural perturbation targets in the project.

There is zero ambiguity regarding sign conventions, distance cutoffs, or aggregation levels.

---

## 1. Mathematical Formulas for Structural Targets

### Target 1: Net Interface Contact Change ($\Delta\text{Contacts}$)
- **WT Contact Set ($\mathcal{C}_{\text{WT}}$):** Any pair of protein residue $i$ and DNA nucleotide $j$ having minimum heavy-atom Euclidean distance $\le 4.50$ Å in the WT co-crystal:
  $$\mathcal{C}_{\text{WT}} = \left\{ (i, j) \;\middle|\; \min_{a \in i, b \in j} \| \mathbf{x}_a^{\text{WT}} - \mathbf{x}_b^{\text{WT}} \| \le 4.50 \text{ \AA} \right\}$$
- **MUT Contact Set ($\mathcal{C}_{\text{MUT}}$):** Defined analogously in the mutant structure:
  $$\mathcal{C}_{\text{MUT}} = \left\{ (i, j) \;\middle|\; \min_{a \in i, b \in j} \| \mathbf{x}_a^{\text{MUT}} - \mathbf{x}_b^{\text{MUT}} \| \le 4.50 \text{ \AA} \right\}$$
- **Net Contact Difference:**
  $$\Delta C = |\mathcal{C}_{\text{MUT}}| - |\mathcal{C}_{\text{WT}}|$$
- **Sign Convention:** Negative values indicate net interface contact dissolution; positive values indicate net contact formation.

---

### Target 2: Net Hydrogen-Bond Remodeling ($\Delta\text{HBonds}$)
- **H-Bond Donor/Acceptor Geometry:** Formed between standard protein donor/acceptor atoms and DNA base/phosphate donor/acceptor atoms with heavy-atom donor-acceptor distance $\le 3.50$ Å:
  $$\mathcal{H} = \left\{ (a_p, b_d) \;\middle|\; \| \mathbf{x}_{a_p} - \mathbf{x}_{b_d} \| \le 3.50 \text{ \AA} \text{ and } (a_p, b_d) \in \text{Donor-Acceptor Pairs} \right\}$$
- **Net H-Bond Difference:**
  $$\Delta H = |\mathcal{H}_{\text{MUT}}| - |\mathcal{H}_{\text{WT}}|$$
- **Sign Convention:** Negative indicates net loss of interfacial hydrogen bonds.

---

### Target 3: Edge-Level Contact Loss ($\text{Contact-Loss}$)
- **Candidate Interface Edges:** Evaluated on all candidate protein residue–DNA nucleotide pairs within 8.0 Å in WT.
- **Physical Contact State in WT:** $c_{ij}^{\text{WT}} = \mathbb{I}(d_{ij}^{\text{WT}} \le 4.50 \text{ \AA})$.
- **Physical Contact State in MUT:** $c_{ij}^{\text{MUT}} = \mathbb{I}(d_{ij}^{\text{MUT}} \le 4.50 \text{ \AA})$.
- **Binary Edge Loss Label:**
  $$Y_{\text{lost}}(i, j) = \begin{cases} 1 & \text{if } c_{ij}^{\text{WT}} = 1 \text{ and } c_{ij}^{\text{MUT}} = 0 \\ 0 & \text{otherwise} \end{cases}$$
- **Evaluation Level:** Edge-level binary classification ($N = 849$ candidate edges in the frozen test set).

---

### Target 4: Edge-Level Contact Gain ($\text{Contact-Gain}$)
- **Binary Edge Gain Label:**
  $$Y_{\text{gained}}(i, j) = \begin{cases} 1 & \text{if } c_{ij}^{\text{WT}} = 0 \text{ and } c_{ij}^{\text{MUT}} = 1 \\ 0 & \text{otherwise} \end{cases}$$
- **Evaluation Level:** Edge-level binary classification ($N = 849$ candidate edges in the frozen test set).

---

### Target 5: Neighbor-Relative Internal Deformation ($\Delta r_i^{\text{internal}}$)
- **Objective:** Quantify local structural strain independent of whole-complex rigid-body rotation and translation.
- **Nearest Neighbors:** Let $\mathcal{N}(i)$ denote the $k=5$ nearest C$\alpha$ neighbors of residue $i$ in the WT structure (excluding $i$ itself).
- **Local Centroids:**
  $$\bar{\mathbf{x}}_{\mathcal{N}(i)}^{\text{WT}} = \frac{1}{k} \sum_{j \in \mathcal{N}(i)} \mathbf{x}_j^{\text{WT}}, \quad \bar{\mathbf{x}}_{\mathcal{N}(i)}^{\text{MUT}} = \frac{1}{k} \sum_{j \in \mathcal{N}(i)} \mathbf{x}_j^{\text{MUT}}$$
- **Relative Vectors:**
  $$\mathbf{r}_i^{\text{WT}} = \mathbf{x}_i^{\text{WT}} - \bar{\mathbf{x}}_{\mathcal{N}(i)}^{\text{WT}}, \quad \mathbf{r}_i^{\text{MUT}} = \mathbf{x}_i^{\text{MUT}} - \bar{\mathbf{x}}_{\mathcal{N}(i)}^{\text{MUT}}$$
- **Internal Deformation Equation:**
  $$\Delta r_i^{\text{internal}} = \| \mathbf{r}_i^{\text{MUT}} - \mathbf{r}_i^{\text{WT}} \|$$
- **Property:** Strictly invariant under any global rigid transformation $\mathbf{R}\mathbf{x} + \mathbf{t}$.

---

### Target 6: Raw C$\alpha$ Displacement ($\Delta \mathbf{x}_{\text{C}\alpha}$)
- **Global Alignment:** Mutual backbone C$\alpha$ atoms between WT and MUT (excluding the mutated residue) are aligned via Kabsch algorithm:
  $$\min_{\mathbf{R}, \mathbf{t}} \sum_{k \ne \text{mut}} \| \mathbf{x}_k^{\text{WT}} - (\mathbf{R}\mathbf{x}_k^{\text{MUT}} + \mathbf{t}) \|^2$$
- **Raw Displacement:**
  $$\text{Disp}_{\text{C}\alpha} = \| \mathbf{x}_{\text{mut}}^{\text{WT}} - (\mathbf{R}\mathbf{x}_{\text{mut}}^{\text{MUT}} + \mathbf{t}) \|$$
- **Scientific Diagnostic Note:** Highly sensitive to distant rigid hinge movements in multi-domain and oligomeric complexes.

---

### Target 7: DNA Groove Width Perturbation ($\Delta W_{\text{groove}}$)
- **Cross-Phosphate Distances:** For all phosphorus atom pairs across opposite DNA strands ($8.0 \le d \le 24.0$ Å):
  - Major Groove Width proxy: 75th percentile of cross-strand P–P distances: $W_{\text{major}} = P_{75}(d_{\text{P-P}})$.
  - Minor Groove Width proxy: 25th percentile of cross-strand P–P distances: $W_{\text{minor}} = P_{25}(d_{\text{P-P}})$.
- **Groove Change:**
  $$\Delta W_{\text{major}} = W_{\text{major}}^{\text{MUT}} - W_{\text{major}}^{\text{WT}}$$

---

### Target 8: Local Pairwise-Distance Perturbation ($\Delta d_{ij}$)
- **Pair Definition:** For any physical interface pair $(i, j)$ where $i \in \text{Protein}$ and $j \in \text{DNA}$ within the local neighborhood:
  $$d_{ij} = \min_{a \in i, b \in j} \| \mathbf{x}_a - \mathbf{x}_b \|$$
- **Local Distance Perturbation:**
  $$\Delta d_{ij} = d_{ij}^{\text{MUT}} - d_{ij}^{\text{WT}}$$
- **Concentric Shells:** Evaluated in radial shells around mutation site: $0-4$ Å, $4-8$ Å, $8-12$ Å, $12-16$ Å, and $>16$ Å.

---

## 2. Metric Identity Standards

The following metrics are explicitly distinguished and never conflated:
1. **Spearman $\rho$ ($r_s$):** Rank-order correlation assessing monotonic ordering.
2. **Pearson $r$:** Linear product-moment correlation.
3. **RMSE:** Root-mean-squared error, sensitive to large outliers.
4. **MAE:** Mean absolute error, robust L1 deviation.
5. **AUROC:** Area under the Receiver Operating Characteristic curve for binary classification.
6. **Brier Score:** Mean squared probability calibration error: $\frac{1}{N}\sum (p_i - y_i)^2$.
7. **F1 Score:** Harmonic mean of precision and recall at defined classification threshold.

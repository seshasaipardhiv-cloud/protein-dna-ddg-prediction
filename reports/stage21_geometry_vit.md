# Stage 21 Architecture: Geometry-Aware Vision Transformer for Protein-DNA Interfaces

## 1. Architectural Philosophy & Inductive Biases

Stage 20 demonstrated that mutation-centered structural tokens outperform flat tabular gradient-boosting models on unseen-family generalization. However, Stage 20's attention mechanism was standard flat self-attention, where token-to-token interactions had to learn spatial relationships purely from token-level scalar distances.

**Stage 21 introduces Geometry-Aware Structural Attention**:
Rather than forcing multi-head dot products to implicitly infer pairwise spatial configurations, 3D geometric relationships are directly encoded into the attention logits:

$$A'_{ij} = \text{softmax}\left(\frac{Q_i K_j^T}{\sqrt{d_k}} + B_{ij}\right)$$

where $B_{ij}$ is a learned relative structural bias parameterized by:
1. Continuous 3D Euclidean distance $d_{ij} = \|r_i - r_j\|_2$ through Gaussian Radial Basis Functions (RBF).
2. Discretized distance shells: $[0, 4), [4, 8), [8, 12), [12, 16), \ge 16$ Å.
3. Topological sequence separation $|\text{pos}_i - \text{pos}_j|$ for intra-chain protein residues.
4. Structural role interaction categories (Protein-Protein, Protein-DNA, DNA-DNA, and special mutation/readout pairs).

---

## 2. Invariant Token Embedding Pipeline

1. **Continuous Feature Projection (16 dimensions):**
   - Radial distance from mutation site ($d_i / 20.0$)
   - Minimum distance to opposing macromolecular partner ($d_{\text{iface}} / 20.0$)
   - Normalized crystallographic B-factor ($B / 100.0$)
   - Local packing density & coordination count
   - Solvent accessibility & residue depth
   - Mutation physicochemical deltas ($\Delta\text{volume}, \Delta\text{charge}, \Delta\text{hydrophobicity}$, etc. on token 1).
2. **Discrete Subtype Embeddings:**
   - 24 classes (20 canonical amino acids + 4 standard DNA nucleotides).
3. **P2 Invariant Positional Encoding:**
   - Radial distance MLP: $\text{Linear}(1 \to d/2) \to \text{GELU} \to \text{Linear}(d/2 \to d)$.
   - Structural role embedding (6 categories).

---

## 3. Parameter Budgets & Model Configurations

In accordance with Stage 20's parameter scaling finding (which showed that models with $>2,000$ params/obs overfit onto development families), Stage 21 strictly preserves the **Small-A parameter regime**:

| Configuration | Description | Added Geometric Parameters | Total Trainable Parameters (V0 Head) | Total Trainable Parameters (V3 Multi-Task) |
| :--- | :--- | :---: | :---: | :---: |
| **G0** | Reimplemented Stage 20 Baseline ViT (Zero geometric bias) | 0 | 594,305 | 660,356 |
| **G1** | ViT + Pairwise Distance Bias (5 bins + 8 RBF kernels) | +52 | 594,357 | 660,408 |
| **G2** | ViT + Distance Bias + Sequence Separation Bias | +76 | 594,381 | 660,432 |
| **G3** | ViT + Distance Bias + Structural Role Bias | +68 | 594,373 | 660,424 |
| **G4** | Full Geometry-Aware ViT (Distance + Sequence + Role) | +92 | 594,397 | 660,448 |
| **G-B** | Scale-B Capacity Diagnostic (embed=160, 5 heads, 5 blocks) | +115 | 1,162,881 | 1,229,239 |

**Key Feature:** Adding complete pairwise 3D geometry into attention requires only **92 additional parameters**, introducing a physically motivated inductive bias without expanding capacity.

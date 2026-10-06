# Stage 21 Relative Attention Formulation & Mechanistic Bias

## 1. Relative Structural Attention Formulation

In standard multi-head self-attention, query and key projections are computed as:
$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$
The raw attention score between token $i$ and token $j$ is:
$$S_{ij} = \frac{Q_i K_j^T}{\sqrt{d_k}}$$

In **Geometry-Aware ViT (G1–G4)**, the attention score is modulated by a pairwise spatial bias tensor $B \in \mathbb{R}^{B \times H \times L \times L}$:

$$S'_{ij} = \frac{Q_i K_j^T}{\sqrt{d_k}} + B_{ij}$$

$$\text{Attention}_{ij} = \frac{\exp(S'_{ij})}{\sum_{k=1}^L \exp(S'_{ik})}$$

---

## 2. Parameterization of the Geometric Bias Tensor $B_{ij}$

For head $h \in \{1, \dots, H\}$, the bias is defined as a sum of biophysical components:

$$B_{ij}^{(h)} = b_{\text{bin}}^{(h)}(\text{bin}(d_{ij})) + \sum_{k=1}^K w_k^{(h)} \exp\left(-\gamma_k (d_{ij} - \mu_k)^2\right) + b_{\text{seq}}^{(h)}(\Delta\text{seq}_{ij}) + b_{\text{role}}^{(h)}(\text{pair\_role}_{ij})$$

### Components:
1. **Distance Shell Embedding ($b_{\text{bin}}$):**
   Discretizes Euclidean space into 5 physically motivated zones:
   - $[0, 4)$ Å: Direct van der Waals / hydrogen bonding contact shell.
   - $[4, 8)$ Å: Immediate local solvation and secondary shell.
   - $[8, 12)$ Å: Extended interface contact domain.
   - $[12, 16)$ Å: Peripheral boundary residues.
   - $\ge 16$ Å: Far-field background residues.
2. **Continuous Radial Basis Function Expansion:**
   8 Gaussian centers $\mu_k \in [0.0, 16.0]$ Å with fixed dispersion $\gamma_k$ projected to $H$ heads via a linear layer. This enables smooth continuous gradients with respect to inter-atomic distances.
3. **Topological Sequence Separation ($b_{\text{seq}}$):**
   Distinguishes sequential neighbors ($|i-j|=1$, peptide bond constraints), local secondary structure ($2 \le |i-j| \le 4$, alpha-helical pitch), and long-range tertiary contacts ($|i-j| > 10$).
4. **Macromolecular Role Pairing ($b_{\text{role}}$):**
   Assigns distinct interaction priors to Protein–Protein, Protein–DNA, and DNA–DNA pairs.

---

## 3. Preservation of Exact SE(3) Invariance

Because every term in $B_{ij}^{(h)}$ depends exclusively on pairwise Euclidean distance $d_{ij} = \|r_i - r_j\|_2$, sequence index difference $|\text{pos}_i - \text{pos}_j|$, or categorical role identifiers, the entire attention mechanism is **strictly invariant under all 3D rotations and translations**:

$$\forall R \in SO(3), \quad t \in \mathbb{R}^3: \quad B(R \cdot \mathbf{r} + t) \equiv B(\mathbf{r})$$

This eliminates coordinate-frame artifacts without requiring artificial data augmentation.

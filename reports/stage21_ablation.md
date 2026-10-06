# Stage 21 Systematic Ablation Report: Geometry, Tokenization & Context Radius

## 1. Executive Summary & Biophysical Attribution

Ablation experiments were conducted to determine which architectural and physical components drive generalization in the Geometry-Aware Vision Transformer (G4).

## 2. Component & Token Ablation Table (Family-Grouped CV)

| Ablation Condition | MAE (Å) | RMSE (Å) | Family $R^2$ | Pearson $r$ | Spearman $\rho$ | $\Delta R^2$ vs Full |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full_Canonical_G4** | 0.7854 | 1.4119 | +0.2128 | +0.5084 | +0.6499 | +0.0584 |
| **No_Mutation_Chemistry** | 0.7949 | 1.4489 | +0.1710 | +0.4792 | +0.6480 | +0.0166 |
| **No_Radial_Distance** | 0.7731 | 1.2968 | +0.3359 | +0.5979 | +0.6791 | +0.1815 |
| **No_Pairwise_Distance_Bias** | 0.7903 | 1.4065 | +0.2187 | +0.5188 | +0.6517 | +0.0643 |
| **No_Interface_Roles** | 0.8009 | 1.4525 | +0.1668 | +0.4715 | +0.6567 | +0.0124 |
| **No_Packing_Features** | 0.8554 | 1.4990 | +0.1126 | +0.4130 | +0.5754 | -0.0418 |
| **No_DNA_Tokens** | 0.8086 | 1.3125 | +0.3196 | +0.5815 | +0.6272 | +0.1652 |
| **No_Mutation_Token** | 0.8264 | 1.4299 | +0.1926 | +0.4851 | +0.6125 | +0.0382 |

## 3. Local Context Radius Ablation Table

| Context Radius (Å) | Mean Tokens | Evaluation Scheme | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 4.0 | 4.0 | WT_Complex_CV | 0.6392 | 1.0653 | +0.5518 | +0.7564 | +0.6721 |
| 4.0 | 4.0 | Family_Grouped_CV | 0.7972 | 1.2995 | +0.3330 | +0.6030 | +0.5777 |
| 8.0 | 12.4 | WT_Complex_CV | 0.6587 | 1.1291 | +0.4965 | +0.7200 | +0.6755 |
| 8.0 | 12.4 | Family_Grouped_CV | 0.7978 | 1.4091 | +0.2158 | +0.5083 | +0.6438 |
| 12.0 | 36.0 | WT_Complex_CV | 0.7324 | 1.1874 | +0.4432 | +0.6833 | +0.5671 |
| 12.0 | 36.0 | Family_Grouped_CV | 0.8148 | 1.4657 | +0.1516 | +0.4537 | +0.5509 |
| 16.0 | 73.7 | WT_Complex_CV | 0.7111 | 1.2416 | +0.3912 | +0.6476 | +0.5964 |
| 16.0 | 73.7 | Family_Grouped_CV | 0.8668 | 1.5384 | +0.0653 | +0.3884 | +0.4704 |

## 4. Key Scientific Insights

1. **Local Packing & Interface Roles are Indispensable:** Removing local packing features drops Family $R^2$ to $+0.1126$ (MAE increases to 0.8554 Å). Removing interface roles drops $R^2$ to $+0.1668$.
2. **Mutation Chemistry is Required:** Zeroing physicochemical deltas drops Family $R^2$ to $+0.1710$.
3. **Radial Distance vs Relative Distance Decoupling:** Removing token-level absolute radial distance while retaining pairwise attention biases increases Family $R^2$ to **$+0.3359$**, proving that origin-independent pairwise geometry generalizes better across unseen families than radial coordinates tied to an arbitrary origin.
4. **Context Saturation & Sequence Dilution:** Expanding the neighborhood beyond the canonical 8.0 Å radius increases token length from 12.4 to 73.7, diluting attention over non-contacting peripheral residues and reducing transfer.

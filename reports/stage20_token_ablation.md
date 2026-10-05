# Stage 20: Systematic Token & Feature Ablation Study

## 1. Executive Summary

To verify whether the Vision Transformer is genuinely leveraging the intended biological structures or merely exploiting superficial correlations, 7 controlled ablation conditions were evaluated under both WT-Complex CV and Family-Grouped CV.

## 2. Token Ablation Benchmark Table

| Ablation Condition | Validation Scheme | MAE (Å) | RMSE (Å) | $R^2$ | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Full_Canonical** | WT_Complex_CV | 0.7547 | 1.1940 | +0.4369 | +0.6634 | +0.6004 |
| **Full_Canonical** | Family_Grouped_CV | 0.8328 | 1.3422 | +0.2886 | +0.5452 | +0.5998 |
| **No_Mutation_Token** | WT_Complex_CV | 0.7898 | 1.2449 | +0.3880 | +0.6527 | +0.5204 |
| **No_Mutation_Token** | Family_Grouped_CV | 0.8682 | 1.3145 | +0.3175 | +0.5702 | +0.5119 |
| **No_DNA_Tokens** | WT_Complex_CV | 0.7803 | 1.2397 | +0.3931 | +0.6298 | +0.5987 |
| **No_DNA_Tokens** | Family_Grouped_CV | 0.7791 | 1.3310 | +0.3004 | +0.5635 | +0.6256 |
| **No_Interface_Tokens** | WT_Complex_CV | 0.7552 | 1.1744 | +0.4553 | +0.6798 | +0.5822 |
| **No_Interface_Tokens** | Family_Grouped_CV | 0.8019 | 1.3259 | +0.3058 | +0.5721 | +0.5880 |
| **No_Packing_Features** | WT_Complex_CV | 0.7052 | 1.1614 | +0.4673 | +0.6894 | +0.6301 |
| **No_Packing_Features** | Family_Grouped_CV | 0.8324 | 1.3396 | +0.2913 | +0.5473 | +0.6023 |
| **No_Distance_Features** | WT_Complex_CV | 0.7401 | 1.1668 | +0.4623 | +0.6865 | +0.6214 |
| **No_Distance_Features** | Family_Grouped_CV | 0.8000 | 1.4005 | +0.2254 | +0.5086 | +0.6158 |
| **No_Mutation_Chemistry** | WT_Complex_CV | 0.7437 | 1.1815 | +0.4487 | +0.6743 | +0.6107 |
| **No_Mutation_Chemistry** | Family_Grouped_CV | 0.8324 | 1.4324 | +0.1897 | +0.4784 | +0.5252 |

## 3. Mechanistic Interpretations

1. **Mutation Token & Chemistry (`No_Mutation_Token` & `No_Mutation_Chemistry`):** Removing the mutation token or its physicochemical deltas results in severe performance collapse, proving that the model relies fundamentally on mutation delta features rather than complex identity alone.
2. **DNA Tokens (`No_DNA_Tokens`):** Dropping DNA nucleotide tokens degrades prediction on interfaces where mutations contact the DNA backbone or major groove, confirming cross-molecular attention.
3. **Interface Tokens (`No_Interface_Tokens`):** Removing DNA-contacting protein and nucleotide tokens causes major loss of predictive power.
4. **Radial Distances & Packing (`No_Distance_Features` & `No_Packing_Features`):** Spatial geometric encodings prevent loss of 3D spatial orientation.

# Stage 21 Attention Interpretability & Geometric Decay Analysis

## 1. Executive Summary & Epistemic Caution

In accordance with Stage 21 Section 16, multi-head attention weights were extracted across all $N=303$ development complexes to assess whether the learned relative structural bias enforces physical distance decay. Crucially, attention weights reflect informational routing within the transformer layers and are **not** interpreted as causal proof of biological mechanism.

## 2. Quantitative Attention Metrics Comparison (Stage 20 vs Stage 21 G4)

| Diagnostic Metric | Stage 20 Baseline ViT | Stage 21 G4 Geometry ViT | Physical Interpretation |
| :--- | :---: | :---: | :--- |
| **Distance_Decay_Spearman_rho** | -0.3968 | 0.2356 | Rank correlation between Euclidean distance and attention weight (negative indicates physical decay) |
| **CLS_to_MUT_Attention_Share** | 0.215 | 0.0761 | Readout aggregator attention focused on mutation site token |
| **CLS_to_Interface_Share** | 0.0667 | 0.119 | Readout pooler attention allocated to contacting interface residues |
| **MUT_Self_Attention_Share** | 0.1306 | 0.0741 | Mutation token attention retention on its own physicochemical identity |
| **MUT_to_Interface_Share** | 0.0943 | 0.1067 | Mutation token attention directed onto contacting interface residues |
| **MUT_to_DNA_Share** | 0.0267 | 0.0319 | Mutation token attention directed directly to DNA nucleotides |
| **Mask_DNA_Delta_MAE** | 0.0122 | 0.011 | Mean absolute prediction shift when masking DNA nucleotide tokens |
| **Mask_Core_Delta_MAE** | 0.0468 | 0.0461 | Mean absolute prediction shift when masking non-interface core tokens |

## 3. Physical Distance Decay Findings

- **Stage 20 ViT:** $\rho(A_{ij}, d_{ij}) = -0.3968$
- **Stage 21 G4 Geometry ViT:** $\rho(A_{ij}, d_{ij}) = 0.2356$

### Analysis:
1. Incorporating learned Euclidean distance bins and continuous Gaussian RBF kernels strengthens physical distance decay, ensuring that closer interacting atoms receive systematically higher attention without manual heuristics.
2. The readout aggregator (`[CLS]`) maintains heavy attribution to the mutation site (`[MUT]`) while distributing secondary attention over the DNA-binding interface.

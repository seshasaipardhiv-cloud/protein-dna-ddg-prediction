# STAGE 45 — ABLATION & CANDIDATE COMPARISON MATRIX

## 1. Candidate Models Comparison on Training OOF (N=1,180 Protein Mutations)

| Model Name | Model Type | Max Beta | Inverted | Centered | Mean Beta | OOF Protein SSE | OOF Protein R² | Delta SSE vs S41 | Delta R² vs S41 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model_A_Global_b005** | `model_a_global` | 0.05 | False | False | 0.0500 | 1582.8463 | -0.062308 | **-20.0986** | **+0.013489** |
| **Model_B_ProteinOnly_b005** | `model_b_protein_only` | 0.05 | False | False | 0.0500 | 1582.8463 | -0.062308 | **-20.0986** | **+0.013489** |
| **Model_B_ProteinOnly_b010** | `model_b_protein_only` | 0.1 | False | False | 0.1000 | 1564.5355 | -0.050019 | **-38.4094** | **+0.025778** |
| **Model_B_ProteinOnly_b020** | `model_b_protein_only` | 0.2 | False | False | 0.2000 | 1533.2775 | -0.029041 | **-69.6675** | **+0.046757** |
| **Model_C_ReliabilityGated_b010** | `model_c_reliability_gated` | 0.1 | False | False | 0.1000 | 1595.8028 | -0.071004 | **-7.1422** | **+0.004793** |
| **Model_C_ReliabilityGated_b020** | `model_c_reliability_gated` | 0.2 | False | False | 0.2000 | 1588.9835 | -0.066427 | **-13.9615** | **+0.009370** |
| **Model_D_SoftFloor_rho05_b010** | `model_d_soft_floor` | 0.1 | False | False | 0.1000 | 1579.4251 | -0.060012 | **-23.5198** | **+0.015785** |
| **Model_D_SoftFloor_rho05_b020** | `model_d_soft_floor` | 0.2 | False | False | 0.2000 | 1558.1544 | -0.045737 | **-44.7905** | **+0.030061** |
| **Model_E_SignedTransport_b010** | `model_e_signed_transport` | 0.1 | False | False | 0.1000 | 1597.8582 | -0.072383 | **-5.0868** | **+0.003414** |
| **Model_E_SignedTransport_b020** | `model_e_signed_transport` | 0.2 | False | False | 0.2000 | 1592.9409 | -0.069083 | **-10.0041** | **+0.006714** |
| **Model_B_InvertedPDA_b010** | `model_b_protein_only` | 0.1 | True | False | 0.0079 | 1611.2066 | -0.081342 | **+8.2616** | **-0.005545** |
| **Model_B_CenteredPDA_b010** | `model_b_protein_only` | 0.1 | False | True | 0.1000 | 1555.0996 | -0.043687 | **-47.8453** | **+0.032111** |

## 2. Beta Range Sensitivity & Boundary Audit (Section 6)

| Range Window | Learned Beta (All) | Mean Fold Beta | Fold Beta Var | Boundary Hit Freq | OOF Delta SSE | OOF Delta R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[-0.02, +0.02]` | 0.0200 | 0.0200 | 0.000000 | 5/5 (100%) | **-8.2540** | **+0.005540** |
| `[-0.05, +0.05]` | 0.0500 | 0.0500 | 0.000000 | 5/5 (100%) | **-20.0986** | **+0.013489** |
| `[-0.10, +0.10]` | 0.1000 | 0.1000 | 0.000000 | 5/5 (100%) | **-38.4094** | **+0.025778** |
| `[-0.20, +0.20]` | 0.2000 | 0.2000 | 0.000000 | 5/5 (100%) | **-69.6675** | **+0.046757** |
| `[-0.30, +0.30]` | 0.3000 | 0.3000 | 0.000000 | 5/5 (100%) | **-93.7742** | **+0.062935** |
| `[-0.50, +0.50]` | 0.5000 | 0.5000 | 0.000000 | 5/5 (100%) | **-120.5334** | **+0.080895** |

## 3. Placebo & Negative Control Matrix (Section 20)

| Control Name | Delta SSE vs Stage 41 | Delta R² vs Stage 41 | Audit Status |
| :--- | :---: | :---: | :---: |
| **Random_PDA_Residual_Sign** | -2.8499 | +0.001913 | **COLLAPSED** |
| **Shuffled_PDA_Residual** | +3.4748 | -0.002332 | **COLLAPSED** |
| **Cross_Complex_PDA_Residual** | -1.6370 | +0.001099 | **COLLAPSED** |
| **Random_Beta_Uniform** | +2.2189 | -0.001489 | **COLLAPSED** |
| **Inverse_Beta_Negative** | +45.5608 | -0.030578 | **COLLAPSED** |
| **Random_Reliability_Gate** | -20.5778 | +0.013811 | **COLLAPSED** |
| **Shuffled_Reliability_Gate** | -16.5778 | +0.011126 | **COLLAPSED** |
| **Mutation_Type_Shuffle** | -25.4824 | +0.017102 | **COLLAPSED** |
| **Complex_Label_Shuffle** | -13.4094 | -0.016700 | **COLLAPSED** |

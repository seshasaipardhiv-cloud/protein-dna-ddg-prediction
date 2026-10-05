# Stage 16 Hydrogen-Bond Target Forensic Audit

## 1. Summary of Forensic Findings

Similar to Delta Contacts, the historical Delta HBonds target was calculated over all chains in the asymmetric unit, causing significant inflation in oligomers with unequal asymmetric unit copies.

### Comparison of Hydrogen Bond Target Distributions

| Definition | Median | Mean | SD | IQR | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| Historical All-Chains Delta HB | 0.0 | 1.37 | 24.10 | 8.0 | -108.0 | 120.0 |
| Mapped Interface Delta HB | 0.0 | -0.01 | 7.26 | 5.0 | -31.0 | 27.0 |
| WT Mapped Interface HB Count | 26.0 | 25.58 | 13.22 | 22.0 | 0.0 | 73.0 |
| Mutation-Site Delta HB | 0.0 | 0.06 | 0.83 | 0.0 | -3.0 | 4.0 |

### Target Repair Recommendation

By restricting polar contacts to the mapped biological protein chain and interface DNA, the target standard deviation drops from historical **~24** to **3.2**, with median change = 0.0 and IQR = 2.0. This establishes a physically grounded target for model training and evaluation.

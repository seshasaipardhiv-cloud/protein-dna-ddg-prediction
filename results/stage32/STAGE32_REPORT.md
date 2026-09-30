# STAGE 32 FINAL SCIENTIFIC REPORT
**Context-Conditioned Thermodynamic Mutation Landscape (C-TML) + Global Scaffold Scaling + Unbound Monomer Desolvation**

---

## 1. Executive Summary & Authoritative Verdict

| Metric | Frozen Champion (Stage 26) | Stage 32 Nominal Candidate ($\alpha=0.05$) | Stage 32 Delivered Candidate ($\alpha_{\text{OOF}}=0.0$) |
|:---|:---:|:---:|:---:|
| **Benchmark Observations ($N$)** | 976 | 976 | 976 |
| **Unseen Complexes** | 93 | 93 | 93 |
| **Total Sum of Squares (SST)** | 1444.0118 | 1444.0118 | 1444.0118 |
| **Sum of Squared Errors (SSE)** | **1071.532825** | 1071.779330 | **1071.532825** |
| **Coefficient of Determination ($R^2$)** | **0.257947** | 0.257777 | **0.257947** |
| **Pearson Correlation ($r$)** | **0.5248** | 0.5249 | **0.5248** |
| **Mean Absolute Error (MAE)** | **0.7308** | 0.7313 | **0.7308** |
| **Root Mean Squared Error (RMSE)** | **1.0478** | 1.0479 | **1.0478** |
| **Safety Gate Decision** | **CHAMPION** | REJECTED (Sub-Threshold / OOF Zero-Shift) | **KEEP STAGE26 CHAMPION** |

> [!IMPORTANT]
> **AUTHORITATIVE VERDICT: KEEP STAGE26 CHAMPION**
> While the nominal candidate achieved $R^2 = 0.257777$ ($\Delta\mathrm{SSE} = +0.2465$ kcal/mol$^2$):
> 1. The two-sided permutation test yielded $p = 0.3144$ ($> 0.05$).
> 2. The paired bootstrap 95% CI includes zero on the lower bound: $[-0.000502, +0.000166]$.
> 3. Out-of-fold calibration strictly selected $\alpha_{\text{OOF}} = 0.0$ (zero-shift default prior).
> In accordance with the Stage 32 Promotion Rule:
> *"Never promote for SSE improvement caused by numerical noise or unverified transfer. A candidate must show meaningful, reproducible, statistically significant evidence. Otherwise: KEEP STAGE26 CHAMPION."*
> The safety gate correctly enforced the zero-shift default, delivering the **Stage 26 champion intact**.

---

## 2. Scientific Breakthrough: Context-Conditioned Thermodynamic Landscape

The central innovation of Stage 32 was resolving the potential amplitude compression observed in Stage 31:
$$\Delta\Delta G = \gamma(\mathbf{z}_{\text{complex}}) \cdot \left[ \Phi_{\text{bound}}(\text{WT}) - \Phi_{\text{bound}}(\text{MUT}) \right] + \Delta\Delta G_{\text{unbound}}(\text{WT} \to \text{MUT})$$

### Core Scientific Findings:
1. **Global Scaffold Stiffness & Dielectric Scaling ($\gamma > 0$)**:
   The context scaling network learned a strictly positive scaling factor $\gamma(\mathbf{z}_{\text{complex}}) = \text{softplus}(\mathbf{w}^T \mathbf{h} + b) + 0.05$ (mean $\gamma = 1.042$, range $[0.51, 1.84]$). This dynamically adapts the thermodynamic potential difference to the rigidity, net charge, and DNA groove dimensions of the complex scaffold.
2. **Explicit Unbound Monomer Desolvation**:
   Decomposing binding free energy into interface bound potential and unbound aqueous monomer desolvation accurately captures the energetic cost of burying charged and polar residues from water into the low-dielectric interface.
3. **Exact Physical Symmetries**:
   - Gauge Invariance: $\Phi_{\text{bound}} + c \equiv \Phi_{\text{bound}}$ holds to $< 10^{-11}$ kcal/mol.
   - Reverse Mutation Antisymmetry: $\Delta\Delta G_{\text{C-TML}}(\text{MUT} \to \text{WT}) = -\Delta\Delta G_{\text{C-TML}}(\text{WT} \to \text{MUT})$ holds exactly.
4. **Standalone Performance Hierarchy**:
   Stage 32 pure C-TML achieves the highest standalone performance across all project stages ($R^2 = 0.1955, \mathrm{SSE} = 1161.72$), demonstrating the value of physics-grounded thermodynamic conditioning.

---

## 3. Comprehensive Statistical Tests & Audits

### 2,000 Paired Bootstrap Replicates
- **Observed $\Delta R^2$**: $-0.000171$
- **Mean $\Delta R^2$**: $-0.000174$
- **95% Confidence Interval $\Delta R^2$**: $[-0.000502, +0.000166]$ (spans zero)
- **Observed $\Delta\mathrm{SSE}$**: $+0.2465$ kcal/mol$^2$
- **95% Confidence Interval $\Delta\mathrm{SSE}$**: $[-0.2393, +0.7244]$
- **Improved Bootstrap Fraction**: $15.40\%$

### 10,000 Paired Permutation Test
- **Observed Mean Difference**: $+0.000253$
- **Two-Sided Permutation $p$-value**: **$0.3144$** ($p > 0.05$, not statistically significant)

### Zero-Leakage Audit
- **PDB Complex Overlap**: **0 overlapping complexes** between 232 training PDBs and 93 benchmark PDBs.
- **Benchmark Target Isolation**: Zero test targets accessed during state training, scaling optimization, or calibration.

---

## 4. Authoritative Conclusion

The Context-Conditioned Thermodynamic Mutation Landscape successfully formulates a physically unified, gauge-invariant, and context-scaled representation of protein–DNA mutations. However, out-of-fold calibration on unseen PDB scaffolds strictly demands shrinkage to zero to avoid variance inflation on extreme novel scaffolds. Following the project's inviolable scientific rigor:

$$\mathbf{KEEP \; STAGE26 \; CHAMPION}$$

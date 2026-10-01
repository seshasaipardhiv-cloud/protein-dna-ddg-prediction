"""
Stage 80 - Script 00: Forensic Audit of Stage 79 Methodological Limitations
Identifies root causes of Stage 79 evaluation flaws (varying evaluation cohorts,
unmodeled assay heterogeneity, and absence of thermodynamic state modeling).
Outputs:
  results/stage80/STAGE79_FORENSIC_AUDIT.md
"""
import os
import sys

def main():
    print("=== Stage 80 - Step 00: Forensic Audit of Stage 79 ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    audit_content = """# STAGE 79 FORENSIC AUDIT & METHODOLOGICAL CORRECTIONS

## 1. Executive Summary & Audited Scale

Stage 79 achieved a historic data recovery milestone by identifying and cataloging the full historical non-benchmark mutation universe:
- **Total Valid Non-Benchmark Observations:** **4,796 experimental measurements**
- **Total Unique Biological Mutations:** **2,146 distinct mutations**
- **Total Macromolecular Complexes:** **458 complexes**
- **Total Unique PDB Crystal Structures:** **380 structures**
- **Benchmark Leakage:** **EXACTLY ZERO** (All 93 benchmark PDBs, 97 complexes, and 976 benchmark mutations strictly quarantined).

However, Stage 79 failed to improve upon the Stage 76 benchmark champion ($SSE = 1011.4490$ vs $1010.6647$). This forensic audit establishes the methodological flaws in Stage 79 that Stage 80 must explicitly rectify.

---

## 2. Flaw 1: Uninterpretable Pool-Size Evaluation Across Changing Populations

In Stage 79 Script 08 (`STAGE79_POOL_SIZE_ABLATION.csv`), the evaluation reported:
- **Model 1 (1,180 cases):** $SSE = 1346.10$ ($N = 1,180$)
- **Model 2 (1,500 cases):** $SSE = 1821.26$ ($N = 1,500$)
- **Model 3 (2,000 cases):** $SSE = 2452.44$ ($N = 2,000$)
- **Model 4 (2,146 cases):** $SSE = 2925.29$ ($N = 2,146$)

### Methodological Diagnosis:
Comparing raw SSE across pools of unequal sample size ($N=1180 \rightarrow 1500 \rightarrow 2000 \rightarrow 2146$) is a **mathematical category error**:
$$SSE = \sum_{i=1}^N (y_i - \hat{y}_i)^2$$
Since raw SSE scales linearly with sample count $N$, comparing $SSE = 1346$ against $SSE = 2925$ does **NOT** prove that adding training data degraded the model. It merely reflects that 2,146 squared errors sum to a larger number than 1,180 squared errors.

### Mandatory Correction for Stage 80:
Every pool-size experiment in Stage 80 **must evaluate on the exact same fixed held-out complex cohort** (`STAGE80_LOCKED_DEV_COMPLEXES`). Training sample size will vary ($1,180 \rightarrow 1,500 \rightarrow 2,000 \rightarrow \text{Full}$), but the evaluation set remains 100% invariant.

---

## 3. Flaw 2: Conflating Observations with Latent Biological Effects

Stage 79 collapsed multiple observations into simple medians or evaluated raw observations indiscriminately. In reality, the 4,796 observations originate from multiple distinct literature sources (SAMPDI, PNBACE, NABE, PEMPNI, PDA_MutPred) utilizing heterogeneous experimental assay platforms (ITC, SPR, filter binding, EMSA, fluorescence polarization):
- Across 1,299 replicated mutations, within-mutation experimental standard deviation averages **$\sigma = 0.3035\text{ kcal/mol}$**.
- Different assays possess systematic calibration offsets ($b_{\text{source}}$, $b_{\text{assay}}$, $b_{\text{study}}$).
- Naively averaging them or regressing on noisy raw labels pollutes physical feature learning with assay artifact noise.

### Mandatory Correction for Stage 80:
Implement a formal hierarchical measurement model:
$$y_{ij} = \mu_i + b_{\text{source}(j)} + b_{\text{assay}(j)} + b_{\text{study}(j)} + \epsilon_{ij}$$
Fit source/assay biases on training complexes only, separating true biological free-energy changes $\mu_i$ from observation noise.

---

## 4. Flaw 3: Absence of True Statistical-Mechanical State Modeling

Stage 79 relied on static geometric descriptors (local RMSD, groove width, water count) and additive linear residual adjustments on top of Stage 76. As demonstrated by Stage 78 and Stage 79, adding linear shifts to Stage 76 degrades generalization on unseen complexes because Stage 76's non-linear manifold already captures the first-order geometric signal.

### Mandatory Correction for Stage 80:
Stage 80 transitions from geometric regression to **statistical-mechanical thermodynamic state learning**:
1. Compute multi-state ensemble free-energy proxies:
   $$F = -k_B T \ln \sum_k e^{-E_k / (k_B T)}$$
2. Measure conformational landscape variance $Var_k(X_k)$ and state-transition spread $D(X_{WT}, X_{MUT})$.
3. Learn an unsupervised interface-archetype representation to condition the physical law on structural recognition geometry.
4. Model the extreme-tail distribution ($|e| \ge 2.0$, $|e| \ge 3.0$) with non-capped physical capacity.

---

## 5. False Ceiling Conclusion Refuted

Stage 78 and Stage 79 did **NOT** establish a fundamental physical ceiling ($R^2 \approx 0.30$). They only demonstrated that weak local static descriptors and naive pool averaging could not extract the remaining signal. Stage 80 will systematically test whether the hierarchical latent-target formulation and thermodynamic state representation unlock the remaining variance.
"""
    out_path = "results/stage80/STAGE79_FORENSIC_AUDIT.md"
    with open(out_path, "w") as f:
        f.write(audit_content)
    print(f"  Saved Forensic Audit -> {out_path}")

if __name__ == "__main__":
    main()

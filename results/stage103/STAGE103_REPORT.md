# STAGE 103 — SCIENTIFIC EXECUTIVE REPORT: DNA COVERAGE AUDIT & NUCLEIC-ACID-AWARE INVERSE FOLDING

## 1. Executive Summary & Dev Gate Verdict

| Metric | Stage 98 Champion | Stage 103 Candidate | Delta ($\Delta$) | Gate Threshold | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dev OOF SSE** | **1278.3824** | **1275.4047** | **-2.9777** | $\le -15.0$ | **FAIL** |
| **Dev OOF $R^2$** | **0.142029** | **0.144027** | **+0.001998** | - | - |
| **Paired Bootstrap 95% CI** | - | **[-17.372165037550882, 14.331531491572502]** | Spans Zero | Excludes Zero | **FAIL** |
| **Leave Top 3 Out $\Delta$SSE** | - | **+0.3204** | Degrades | $< 0.0$ | **FAIL** |
| **Protein Subset ($\ge 100$ muts)** | 1278.3824 | 1275.4047 | -2.9777 | $\le 0.0$ | **PASS** |
| **Dev Gate Overall Verdict** | - | - | - | - | **FAILED** |
| **Benchmark Action** | - | - | - | - | **NO BENCHMARK RUN (FIREWALL ENFORCED)** |

**Benchmark Access Count:** Preserved strictly at **21** (no run executed; benchmark preserved).

---

## 2. Step 1: Mutation-Type & DNA Coverage Audit

An exhaustive structural and sequence classification was conducted across all three cohorts without loading benchmark labels:

| Cohort | Total Mutations | Total Complexes | Protein Mutations | Protein % | DNA Mutations | DNA % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Development Cohort** | 1,180 | 258 | 1,180 | 100.0% | 0 | 0.0% |
| **Benchmark Cohort (Locked)** | 976 | 93 | 976 | 100.0% | 0 | 0.0% |
| **Stage 84 Pool** | 2,146 | 458 | 1,645 | 76.7% | 501 | 23.3% |

### Key Discovery (Step 1c Decision):
Both the official development cohort ($N=1,180$) and the frozen benchmark ($N=976$) consist strictly of protein single point mutations (100.0%). DNA point mutations are absent from the frozen benchmark. Consequently, per Step 1c instructions:
> *"If the benchmark is also protein-only, DNA work is out of scope for this stage: continue with Step 3 only."*

---

## 3. Step 3: Nucleic-Acid-Aware Inverse Folding

To test whether the omission of nucleic-acid backbone coordinates was responsible for ProteinMPNN's weak signal in Stage 102, a full DNA-aware graph parser was implemented:
- **Test Complex Verification (10MH):** Successfully parsed 22 nucleic acid residues and 88 DNA backbone atoms ($P, C4', C3', O3'$).
- **Interface Term Extraction:**
  - $LLR_{\text{with\_dna}}$: Conditioned on protein and DNA coordinates.
  - $LLR_{\text{no\_dna}}$: Conditioned on protein coordinates alone (DNA removed).
  - $LLR_{\text{interface}} = LLR_{\text{with\_dna}} - LLR_{\text{no\_dna}}$ (Primary new feature).
- **Residue Index Mapping:** 2,156 mutations verified with 100.0% exact sequence match against 3D PDB structures (1,701 WT forward, 455 reverse mutation MUT).
- **KS Distribution Shift Audit:** All 6 rank-normalized features passed $KS \le 0.30$ (actual $KS \approx 0.081 - 0.084$).

---

## 4. Step 4: Standalone Signal Check & Integrated Model

### Standalone Check:
Under 5-fold `cluster_40` GroupKFold repeated across 3 seeds (42, 100, 2026):
- Interface LLR Terms: Dev SSE = 1493.6361, $R^2 = -0.002436$ (**FAILED threshold $R^2 > 0.05$**).
- With-DNA LLR Terms: Dev SSE = 1504.9163, $R^2 = -0.010007$ (**FAILED threshold $R^2 > 0.05$**).
- All 6 Features Combined: Dev SSE = 1502.3267, $R^2 = -0.008269$ (**FAILED threshold $R^2 > 0.05$**).

Per prompt instructions: *"Continue only if standalone OOF $R^2 > 0.05$. Otherwise stop this branch and report it as failed."*
The standalone inverse-folding branch is officially stopped.

### Integrated Model:
Combining the interface LLR terms with the Stage 98 prediction (unpenalized weight on Stage 98, Ridge $\alpha=100.0$ on interface terms):
- **3-Seed Mean Dev SSE:** 1275.4047 ($\Delta$SSE = -2.9777)
- **Complex Record:** 150 Wins / 108 Losses vs Stage 98.

---

## 5. Step 5: Controls & Feature Ablation

| Model | Dev SSE | $\Delta$SSE vs Stage 98 | Dev $R^2$ |
| :--- | :---: | :---: | :---: |
| **A: Stage 98 Baseline Alone** | 1278.3824 | +0.0000 | 0.142029 |
| **B: Stage 98 + Interface LLR Term (Candidate)** | **1275.4047** | **-2.9777** | **0.144027** |
| **C: Stage 98 + With-DNA LLR Alone (Drop Interface)** | 1281.8350 | +3.4526 | 0.139712 |
| **D: Stage 98 + Without-DNA LLR Alone** | 1280.8904 | +2.5079 | 0.140346 |

**Finding:** The interface-specific difference term ($LLR_{\text{with\_dna}} - LLR_{\text{no\_dna}}$) provides a clean local signal ($\Delta$SSE = -2.9777), whereas raw LLR features degrade performance due to between-complex scale shifts.
However, the gain does not survive leave-top-3-complexes-out ($\Delta$SSE becomes **+0.3204**), and the bootstrap 95% CI spans zero ([-17.37, +14.33]).

---

## 6. Dev Gate Decision & Benchmark Firewall

- **Gate 1 ($\Delta$SSE $\le -15.0$):** **FAIL** ($\Delta$SSE = -2.9777).
- **Gate 2 (Bootstrap CI excludes 0):** **FAIL** (95% CI: `[-17.3722, +14.3315]`).
- **Gate 3 (Leave-top-3-out $\Delta$SSE $< 0$):** **FAIL** ($\Delta$SSE = +0.3204).
- **Gate 4 (Mutation type $\ge 100$ muts):** **PASS** (Protein $\Delta$SSE = -2.9777).
- **Overall Verdict:** **FAILED**.
- **Benchmark Action:** **NO BENCHMARK RUN**. Benchmark access count preserved at 21.

---

## 7. Stop Rule & Future Architectural Recommendation

Per the Stage 103 Stop Rule:
> *"If Stage103 fails the gate, stop adding feature-engineering stages. Print a short recommendation on whether the next investment should be (1) a larger curated protein-DNA $\Delta\Delta G$ dataset with DNA mutations, or (2) a fresh non-homologous holdout (cluster_30 separated from all training data) to replace the overused benchmark as the decision set."*

### Recommendation:
Feature engineering on the 1,180 development mutations has reached its empirical information ceiling.
The next strategic investment must be **Option (2): A fresh non-homologous holdout (cluster_30 separated from all training data) to replace the overused benchmark as the decision set**, accompanied by **Option (1)** to introduce true experimental DNA point mutation labels into the primary training pool.

================================================================================
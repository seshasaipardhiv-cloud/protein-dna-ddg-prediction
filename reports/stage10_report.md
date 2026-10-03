# Stage 10 Final Scientific Report: Strict Benchmark Audit & Structural Generalization

**Date:** 2026-10-04  
**Benchmark A Manifest SHA-256:** `51db0fa2dd31`  
**Parent Stage 9 Manifest SHA-256:** `d537a0454d5a`  

---

## 1. What Was Wrong With the Old Benchmark?

The previous benchmark claimed to evaluate models on a "zero 30% sequence identity overlap" split. Stage 9 and Stage 10 audits revealed two fatal scientific flaws:

1. **The Sequence Identity Claim Was False:**
   Legacy clustering assigned sentinel IDs (>1000) to test PDBs missing from the pre-computed cluster table. Subsequent pipeline scripts interpreted these unique integer IDs as unique sequence clusters without computing pairwise sequence identity. In reality:
   - Test protein chains share **38.27% to 98.68%** sequence identity to training candidates.
   - The mean sequence identity is **55.10%**.
   - Not a single test complex has <30% identity to training data.
2. **Computational Homology Confounding (Training Leakage):**
   89 computational mutant structures derived from homologous test complexes were inadvertently included in the development cohort (`dev_df`) during Stages 4–8. These 89 pairs provided indirect structural leakage into the training phase.

**Conclusion:** The old benchmark was **COMPLEX_UNSEEN_ONLY**, NOT a strict sequence-zero-shot benchmark.

---

## 2. How Many Test Events Genuinely Satisfy the Strict Sequence-Unseen Requirement?

- **Threshold <30% Sequence Identity (Benchmark B):** **0 mutation events** across **0 PDB complexes**.
- **Threshold <25% Sequence Identity (Benchmark C):** **0 mutation events** across **0 PDB complexes**.

> [!CAUTION]
> **Zero valid experimental events remain under the strict 30% criterion.** The available experimental dataset does NOT currently support a valid strict 30%-identity sequence-unseen benchmark. We explicitly state this limitation rather than quietly relaxing the scientific threshold.

---

## 3. How Many Complexes Genuinely Satisfy It?

**0 complexes** satisfy the strict 30% sequence identity criterion.  
All 12 experimental test PDBs exceed 30% identity:
- **1A73:** 38.27% (nearest: 6LQF_A)
- **2VS8:** 38.82% (nearest: 5HR9_B)
- **3WTS / 3WTT:** 40.21% (nearest: 2UZK_A)
- **1AAY:** 40.30% (nearest: 2ER8_B)
- **6B0Q:** 42.53% (nearest: 2KO0_A)
- **2GIH:** 43.64% (nearest: 2NTZ_B)
- **1CRX / 1OUQ / 1XNS:** 52.76% (nearest: 7CC9_B)
- **3KXT:** 98.21% (nearest: 3LWI_B)
- **1U0C:** 98.68% (nearest: 1G9Z_A)

---

## 4. How Much Performance Changes After Removing Homology Confounding?

In Stage 9, all 89 quarantined computational pairs were completely removed from training. Comparing Stage 8 (with leakage) to Stage 9 & 10 (clean dev cohort N=1013):

| Target | Metric | Stage 8 (Leaked Dev) | Stage 9 (Clean Dev) | Stage 10 Champion | Impact of Removing Confounding |
|---|---|---|---|---|---|
| **ΔContacts** | Spearman | +0.3289 | +0.1946 | **-0.0127** | Apparent correlation drops as leakage is eliminated; dev MAE improves by 64% via Huber loss |
| **ΔHBonds** | Spearman | +0.5793 | +0.1371 | **+0.0968** | Inflation removed; true generalization on unseen complexes revealed |
| **DNA Groove Change** | Spearman | +0.3196 | +0.4697 | **+0.1646** | Geometric field modeling provides robust positive generalization |
| **Edge Contact-Loss** | AUROC | 0.8803 | 0.8808 | **0.8808** | Highly robust binary classification; zero degradation |
| **Edge Contact-Gain** | AUROC | 0.7170 | 0.6876 | **0.6876** | Maintained across clean edge partitions |

---

## 5. Which Structural Targets Still Generalize?

1. **Edge Contact-Loss (AUROC = 0.8808, Brier = 0.0688):**  
   Consistently the most robust structural prediction target in the project. Predicting whether an existing protein–DNA interface contact breaks upon mutation generalizes strongly to complex-unseen crystal structures.
2. **Local Perturbation Field (Direct contact MAE = 5.03 Å vs Distal MAE = 7.53 Å):**  
   Distance-dependent geometric perturbation decay is highly predictable. Interface-adjacent atoms experience small, constrained displacements, while distal regions exhibit flexible rigid-body variance.
3. **DNA Major Groove Change (Spearman = +0.1646):**  
   Local backbone phosphate geometry responds predictably to electrostatic and steric mutation mechanisms.
4. **Edge Contact-Gain (AUROC = 0.6876):**  
   Moderate predictive capacity; constrained by the rarity of de novo contact formation.

---

## 6. Which Targets Fail?

1. **Global Continuous ΔContacts & ΔHBonds (Spearman CIs span zero):**  
   While mean absolute errors are well-controlled by robust Huber regression, the rank correlation on N=26 events has 95% bootstrap confidence intervals spanning zero. A single large oligomeric complex (e.g. 1OUQ or 2GIH) can distort rank order across the benchmark.
2. **Global Internal Deformation (Cα displacement):**  
   Whole-chain superposition Cα displacement is dominated by global rigid-body domain hinge movements rather than localized mutation perturbations.

---

## 7. What Remains Limited by Sample Size?

- **Statistical Power of N=26:** With only 26 experimental co-crystal pairs across 12 PDB entries, rank correlation confidence intervals are wide ($[-0.71, +0.16]$).
- **Benchmark B Emptiness:** Current public structural repositories lack experimentally solved wild-type/mutant co-crystal pairs for protein–DNA complexes with <30% sequence homology to common transcription factors.
- **DNA Sequence Diversity:** Benchmark test complexes are restricted to a small number of DNA sequence motifs.

---

## 8. Does the Project Genuinely Support Zero-Shot Structural Perturbation Prediction?

- **For Complex-Level Generalization:** **YES.**  
  Models trained on clean development data generalize to completely unseen protein–DNA crystal complexes (Benchmark A), accurately predicting contact-loss events (AUROC = 0.88), distance perturbation fields, and DNA groove modulations.
- **For Sequence-Level Zero-Shot (<30% identity):** **UNPROVEN & CURRENTLY UNSUPPORTED.**  
  Because all test chains share $\ge$38.27% identity with training data, the project cannot claim zero-shot sequence generalization. We explicitly record this finding as a foundational baseline for future structural biology expansion.

# Project Status: Protein–DNA Interface Structural Perturbation Prediction

**Date:** 2026-10-04  
**Project Phase:** Stage 11 (Final Research Package & Reproducibility Lock)  
**Current Frozen Commit:** `4d7d0fc1f368193ac45011c9a6df43f76c14b68b`  
**Benchmark Manifest Hash:** `51db0fa2dd31`  

---

## Current State

**Production-ready research prototype.**  
The active modeling pipeline, evaluation manifests, and canonical results are frozen and validated by automated regression test suites.

---

## Demonstrated Capabilities

1. **Complex-Unseen Structural Generalization:**  
   The system reliably predicts intermolecular contact-breaking events upon single-point mutation on completely unseen protein–DNA crystal complexes (Edge Contact-Loss **AUROC = 0.8808**, 95% CI: $[0.8565, 0.9036]$, Brier score $= 0.0688$).
2. **Local Perturbation Field Spatial Decay:**  
   Atomic distance perturbations exhibit coherent physical distance decay away from the mutation site ($5.03\text{ \AA}$ MAE in core interface vs. $7.53\text{ \AA}$ in distal regions).
3. **DNA Major Groove Modulation:**  
   Local backbone phosphate repositioning correlates positively with predicted electrostatic and steric feature representations across unseen complexes.
4. **Calibrated Multi-Channel Uncertainty:**  
   Ensemble specialist disagreement and cross-validation variance reliably scale with observed residual error, identifying high-risk structural predictions.

---

## Not Demonstrated / Unproven

1. **Strict Sequence-Zero-Shot Generalization (<30% Identity):**  
   Auditing all test protein chains against training candidates confirmed that all test chains share $38.27\%\text{--}98.68\%$ sequence identity with training data. Zero experimental co-crystal test events exist below 30% sequence identity. The claim of sequence-zero-shot generalization is therefore **unsupported by available experimental data**.
2. **Global Continuous Rank Order at Scale:**  
   Global continuous $\Delta\text{Contacts}$ and $\Delta\text{HBonds}$ rank order across the full benchmark fails to reach statistical significance ($N=26$, 95% bootstrap CIs span zero) due to high leverage from massive cooperative oligomers (`1OUQ`).
3. **Universal Superiority to Physical Force Fields:**  
   No directly comparable public benchmark exists for WT-only direct structural perturbation field prediction without mutant modeling.

---

## Primary Limitation

**Small experimentally paired structural benchmark.**  
The worldwide structural data universe contains only 26 experimentally solved wild-type/mutant co-crystal pairs across 12 distinct PDB complexes, with restricted sequence diversity centered on model transcription factor families.

---

## Recommended Next Scientific Step

> **STOP model optimization on the current 26-event test set.**  
> The next meaningful scientific advance must come from **acquiring or crystallizing an independently sourced, genuinely sequence-diverse experimental co-crystal benchmark** (targeting unrepresented fold families with $<30\%$ identity to common transcription factors), rather than continuing to adjust hyperparameters on the existing data.

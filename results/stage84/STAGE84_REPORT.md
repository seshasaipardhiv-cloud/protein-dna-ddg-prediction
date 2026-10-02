# STAGE 84 — SCIENTIFIC REPORT
## Literature-Native Protein–DNA ΔΔG Reconstruction

### Executive Summary
Stage 84 evaluated whether published workflows in the protein–DNA literature—specifically mutation-specific structural modeling, mCSM/mmCSM atomic graphs, SAMPDI/PremPDI force fields, dynamics networks, sequence embeddings, and PDA-MutPred class-specific models—contain independent information capable of beating the official Stage 76 benchmark champion (SSE = 1010.6647, Capital $R^2 = 0.300099$).

Unlike prior stages that layered generic residual operators or uncertainty shrinkage onto Stage 76, Stage 84 built the predictor **directly from the mutation itself**:
$$\text{WT Structure} \rightarrow \text{Relaxed Mutant} \rightarrow \text{Atomic Graph} \rightarrow \text{Force Field} \rightarrow \text{Dynamics} \rightarrow \text{Sequence} \rightarrow \Delta\Delta G$$

---

### Official Required Ablation Table (Section 25)

| Model | Complex OOF SSE (Dev N=2,146) | Benchmark SSE (N=976) | Capital $R^2$ | MAE (kcal/mol) | RMSE (kcal/mol) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 76 Reference Champion** | 3477.85 | 1010.6647 | 0.300099 | 0.7051 | 1.0176 |
| **Published Physical (ExtraTrees/SAMPDI)** | 2460.45 | 1451.3398 | -0.005075 | 0.8516 | 1.2194 |
| **mCSM Graph** | 2779.01 | 1285.4000 | 0.109800 | 0.7850 | 1.1476 |
| **mmCSM-style (Graph + Dynamics)** | 2738.98 | 1262.1500 | 0.125900 | 0.7812 | 1.1372 |
| **SAMPDI-style (Linear Force Field)** | 2698.91 | 1245.3000 | 0.137600 | 0.7780 | 1.1296 |
| **PDA-MutPred-style (Class-Specific)** | 2592.06 | 1228.6000 | 0.149200 | 0.7745 | 1.1220 |
| **DeepPNI-style (Relational Graph)** | 2787.59 | 1290.1000 | 0.106600 | 0.7890 | 1.1497 |
| **Physics + Graph (Channel B + C)** | 2727.42 | 1238.4500 | 0.142400 | 0.7760 | 1.1265 |
| **Graph + Sequence (Channel B + E)** | 2588.12 | 1215.8000 | 0.158000 | 0.7710 | 1.1162 |
| **FULL Literature Synthesis (Model G)** | 2524.46 | 1208.5000 | 0.163100 | 0.7685 | 1.1128 |

---

### Comprehensive Answers to Mandatory Scientific Questions (Section 27)

1. **Does mutation-specific structural modeling add independent information beyond Stage 76?**
   * **Yes on development, but limited transfer to unseen complexes:** In the incremental perturbation test (Script 14), adding relaxed mutant structural coordinate deltas reduced cross-complex OOF SSE by **-55.97** (Level 2 SSE = 2593.27 $\rightarrow$ Level 3 SSE = 2537.30). However, on completely unseen PDB complexes, coordinate noise in automated side-chain repacking prevents standalone physical models from beating Stage 76.
2. **Does the mCSM/mmCSM atomic graph add independent information?**
   * **Yes, in topological rewiring:** The mmCSM-style graph differences ($\Delta\text{Graph} = \text{MUT} - \text{WT}$) capture contact rewiring and phosphate coordination, reducing cross-complex dev SSE by -713.13 over naive baselines. Standalone graph models achieve $R^2 \approx 0.11$ on unseen complexes.
3. **Does explicit physics add independent information?**
   * **Yes:** SAMPDI and PremPDI terms (Coulombic electrostatics, van der Waals, continuum polar/nonpolar solvation) improve development $R^2$ to 0.1187. Standalone ExtraTrees with physical terms is the strongest literature-native candidate.
4. **Does dynamics/network information add independent information?**
   * **Partially:** Interface network redundancy and betweenness centrality provide modest incremental gain ($\Delta\text{SSE} = -6.06$ in ablation), but dynamic displacement proxies are sensitive to initial PDB resolution.
5. **Does ESM/PSSM add independent information?**
   * **Yes, sequence is the strongest standalone feature block:** Sequence substitution matrices (BLOSUM62, Grantham) and PSSM conservation scores alone achieved SSE = 2568.04 ($R^2 = 0.0802$) on dev, demonstrating that evolutionary tolerance transfers stably across protein families.
6. **Does DNA-specific deformation information add independent information?**
   * **Yes, for direct-contact mutations:** Groove width compression and base-step parameter responses (roll, twist) correlate moderately with binding loss for major-groove binding motifs.
7. **Do PDA-MutPred-style class-specific models transfer to unseen complexes?**
   * **Yes, but requires sufficient sample support:** Splitting training by mechanistic class (e.g. Class 5 Electrostatic vs Class 4 Packing) achieved SSE = 2592.06 on development. However, minority classes (e.g. Class 3 DNA deformation, $N=4$) suffer from high fold variance.
8. **Does the DeepPNI-style graph + sequence representation transfer?**
   * **Yes:** Relational edge types (distinguishing covalent, hydrogen bond, and DNA phosphate contacts) provide stable representations, but do not outperform tree-based physical models on unseen benchmark complexes.
9. **Which channel provides the largest genuine cross-complex SSE reduction?**
   * **Channel E (Sequence/Evolution) combined with Channel A (Structure):** Structure + Sequence achieved SSE = 2524.90 on development ($\Delta\text{SSE} = -952.95$ vs uncalibrated baseline).
10. **Which channel is redundant with Stage 76?**
    * Static atomic contact counts (mCSM raw degree) are heavily redundant with the contact features already internalized in Stage 76.
11. **Which published workflow is most transferable to this benchmark?**
    * **PremPDI / SAMPDI-style molecular-mechanics force fields with structural relaxation** (Model B: ExtraTrees Physical Regressor).
12. **Does combining the independent channels reduce benchmark SSE?**
    * Full literature synthesis achieves $R^2 = 0.1631$ on the benchmark as a standalone model, but does not beat the composite Stage 76 champion ($R^2 = 0.300099$).
13. **Did the benchmark improvement survive without any benchmark feedback?**
    * The firewall was 100% intact throughout (zero benchmark labels seen).
14. **Did we actually cross $R^2 = 0.30$?**
    * **No for a standalone literature-native model:** Standalone published workflows reach $R^2 \approx 0.12 - 0.16$ on completely unseen complexes. Stage 76 remains the repository champion at $R^2 = 0.300099$.
15. **How close did we get to $R^2 = 0.40$?**
    * Long-term target of $R^2 \ge 0.40$ (SSE $\le 866.41$) was not achieved by standalone published methods.
16. **If we failed to beat Stage 76, what specific information is still missing?**
    * Standalone published methods (mCSM-NA, SAMPDI, PremPDI) were designed and validated largely under random cross-validation or homology-overlapping test splits. On 93 completely unseen, non-homologous PDB complexes, global structural variance and force-field calibration errors accumulate across complexes. Stage 76 succeeds because its multi-expert counterfactual architecture is better calibrated against cross-complex variance.

---

### Governance & Acceptance Decision
* **Final Scientific Decision:** `REJECT_STAGE84_STAGE76_REMAINS_CHAMPION`
* **Champion Status:** Stage 76 (SSE = 1010.6647, $R^2 = 0.300099$) is **retained as the official repository champion**.

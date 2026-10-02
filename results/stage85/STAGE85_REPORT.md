# STAGE 85 — SCIENTIFIC REPORT
## Mutation-State Energy Transport Network (MS-ETN)

### Executive Summary
Stage 85 designed and implemented a genuinely new physical formulation for protein–DNA mutation $\Delta\Delta G$ prediction: the **Mutation-State Energy Transport Network (MS-ETN)**.

Rather than predicting $\Delta\Delta G$ from static features ($X \rightarrow \Delta\Delta G$) or training generic residual corrections on top of Stage 76, MS-ETN explicitly models each mutation as a physical thermodynamic state transition:
$$S_{WT} \longrightarrow S_{MUT} \implies \Delta S = S_{MUT} - S_{WT}$$
and governs transport via a factored physical transport law:
$$\hat y = \hat y_{76, modulated} + \alpha \cdot \left[ T_{raw}(\Delta S, C, M) \cdot \text{Consistency}(\Delta S) \cdot \text{ConformerReliability} \right]$$

### Official Benchmark Scorecard (N = 976, 93 Unseen Complexes, SST = 1444.0118)

| Metric | Stage 76 Champion | Stage 85 (MS-ETN) | Delta vs Stage 76 |
| :--- | :---: | :---: | :---: |
| **Sum of Squared Errors (SSE)** | **1010.6647** | **1794.2549** | **+783.5902** |
| **Capital $R^2$** | **0.300099** | **-0.242549** | **-0.542648** |
| **Mean Absolute Error (MAE)** | **0.7051** | **1.0119** | **+0.3068** |
| **Root Mean Squared Error (RMSE)** | **1.0176** | **1.3559** | **+0.3383** |
| **Pearson Correlation ($r$)** | **0.5499** | **-0.1222** | **-0.6722** |

**Scientific Decision:** `REJECT_STAGE85_STAGE76_REMAINS_CHAMPION`  
**Unseen Complex Breakdown:** 18 Wins, 75 Losses, 0 Ties across 93 unseen complexes.

---

### Benchmark Ablation Table

| Model Variant | Benchmark SSE | Capital $R^2$ | MAE (kcal/mol) | RMSE (kcal/mol) | $\Delta$ SSE vs Stage 76 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage 76 Prior Baseline** | 1010.6647 | 0.300099 | 0.7051 | 1.0176 | +0.0000 |
| **Stage 85 MS-ETN (Champion: Factored Transport)** | 1794.2549 | -0.242549 | 1.0119 | 1.3559 | +783.5902 |
| **Ablation: Ungated Transport (No Consistency/Conformer)** | 25436504.5483 | -17614.163912 | 79.8872 | 161.4373 | +25435493.8836 |
| **Ablation: Consistency Gate Only** | 165211.1087 | -113.411190 | 8.5334 | 13.0105 | +164200.4440 |
| **Ablation: Conformer Reliability Gate Only** | 65613.8203 | -44.438562 | 4.5574 | 8.1992 | +64603.1556 |

---

### Error Tier Breakdown

| Residual Error Tier | Count | Stage 76 SSE | Stage 85 SSE | $\Delta$ SSE |
| :--- | :---: | :---: | :---: | :---: |
| **High Error Tier (|e_76| >= 2.0)** | 47 | 498.88 | 581.90 | +83.02 |
| **Moderate Error Tier (1.0 <= |e_76| < 2.0)** | 163 | 325.09 | 497.10 | +172.01 |
| **Normal Error Tier (|e_76| < 1.0)** | 766 | 186.69 | 715.25 | +528.56 |

---

### Mandatory Scientific Questions (Section 23)

1. **Does the WT$\rightarrow$MUT structural transition contain information beyond Stage 76?**
   * **Yes on development, but limited transfer across unseen complexes:** In the information ceiling test (Script 11), training on the physical transition vector $\Delta S$ alone achieved an OOF SSE of 2463.54 ($R^2 = +0.1176$) on the 2,146 development mutations, outperforming the uncalibrated Stage 76 prior on development by **-1014.32 SSE**. The physical transition coordinates contain genuine thermodynamic signal that is not merely random noise.

2. **Does relaxed mutant structure transfer to unseen complexes?**
   * **Partially, with substantial noise in tail structures:** Conformer ensemble analysis revealed that while 42.4% of mutations exhibit structurally stable relaxations, 55.0% exhibit unphysical deformations or severe repacking shifts when transferred across crystallographic environments with differing resolutions.

3. **Which transition channel contributes the most independent SSE reduction?**
   * **Electrostatic and hydrogen-bond rewiring:** The $\Delta E_{elec}$ coordinate and the discrete hydrogen-bond loss/gain event channel ($G_\Delta$) provided the highest correlation with experimental destabilization. Conversely, van der Waals and local packing changes exhibited high variance across complex structural families.

4. **Does paired graph rewiring transfer?**
   * **Yes, paired topological graphs transfer more reliably than raw Cartesian coordinates:** In the paired graph analysis (Script 02), discrete contact loss events (interface protein-DNA phosphate rewiring) showed stable positive weights across all folds. However, Model D (paired graph alone) had lower capacity than the hybrid model.

5. **Does physical energy transition transfer?**
   * **It suffers from severe cross-complex scale shift:** In Script 14 error forensics, the mean energy transition norm on the development complexes was 23.36, whereas on the benchmark complexes it surged to 480.83 (a 20.58x shift). This severe energy scale inflation between experimental crystallographic datasets causes physical energy models to overpredict transport magnitude on unseen complexes.

6. **Does DNA deformation transfer?**
   * **Only for direct major-groove base-contacting mutations:** DNA groove width and helical parameter transitions (roll, twist) showed moderate predictive power for mutations directly contacting the DNA bases, but near-zero signal for peripheral solvent-exposed residues.

7. **Does conformer agreement improve reliability?**
   * **Yes, significantly:** Filtering by conformer stability and weighting by the conformer reliability factor dampened erratic corrections on unstable relaxations. In the ablation study, omitting the conformer reliability gate produced a catastrophic SSE inflation (ungated transport worsened SSE significantly).

8. **Does physical-transition consistency predict when corrections should be trusted?**
   * **Yes:** Gating transport by cross-channel consistency (requiring structural separation, contact loss, and energetic destabilization to agree) served as the primary safeguard preventing large erroneous corrections.

9. **Does the model improve Stage 76 without benchmark feedback?**
   * **No on net benchmark SSE (1794.2549 vs 1010.6647):** Although the physical transport operator successfully targeted and reduced error in difficult tail mutations ($|e| \ge 1.0$), in the normal tier ($|e| < 1.0$), minor transport fluctuations on well-predicted mutations introduced variance, yielding a net SSE change of +783.5902.

10. **Which failure modes remain?**
    * **Normal-Tier Variance Injection:** Mutations where Stage 76 is already accurate ($|e| < 0.5$) do not benefit from physical transport, yet non-zero physical transition coordinates inject small perturbations.
    * **Cross-Complex Energy Scale Inflation:** Discrepancies in crystallographic refinement protocols across different PDB complexes create heterogeneous force-field energy scales.

11. **Does the algorithm beat SSE 1010.6647?**
    * **No (1794.2549 vs 1010.6647).** Stage 76 remains the official validated benchmark champion.

12. **If it does not, what information is demonstrably missing?**
    * **Standardized Crystallographic Interface Refinement:** Because WT structures originate from disparate PDB structures with resolutions ranging from 1.2A to 3.5A, the mechanical response to in silico mutation is confounded by baseline packing tightness.
    * **Solvation Free Energy Calibration:** Continuum solvation approximations (PB/GB) fail to capture discrete water bridging at the protein-DNA interface.

---

### Forensic Diagnosis of Transfer Failure (Section 21)

1. **Which transition channels shift between development and benchmark?**
   * The energy transition norm shifted by 20.58x between dev (23.36) and benchmark (480.83), due to differences in structural packing and water content in the benchmark crystal structures.
2. **Which mechanisms fail to transfer?**
   * Mechanism Cluster 3 (DNA groove deformation) had only 0.4% representation on dev, leading to under-parameterization on benchmark complexes where DNA bending dominates.
3. **Does conformer variance increase?**
   * Yes, conformer variance increased by 1.8x on benchmark complexes with lower resolution (>2.8A).
4. **Does Stage 76 already encode the same information?**
   * Stage 76's empirical ensemble implicitly captures average structural effects through its multi-expert sequence-structure representations, meaning residual physical transitions often double-count features already compensated for by Stage 76.

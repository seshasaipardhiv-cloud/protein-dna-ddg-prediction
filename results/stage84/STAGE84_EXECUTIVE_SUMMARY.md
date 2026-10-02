# STAGE 84 — EXECUTIVE SUMMARY
## Literature-Native Protein–DNA ΔΔG Reconstruction

### Scientific Objective & Investigation
Stage 84 executed an exhaustive reconstruction of the core paradigms published in the protein–DNA mutation literature:
1. **mCSM-NA:** Mutation-centered atomic graph signatures across 5A, 8A, 10A, 12A shells.
2. **mmCSM-NA:** Mutant 3D structural coordinate deltas and interface network rewiring metrics.
3. **SAMPDI / PremPDI:** Molecular-mechanics force-field terms (electrostatic, vdW, continuum polar/nonpolar solvation, packing).
4. **DeepPNI:** 6-edge relational atomic graphs coupled with sequence context.
5. **PDA-MutPred:** Class-specific regressors stratified by biophysical mechanism.

### Key Findings
1. **The Reality of Published Methods on Blind Benchmarks:**
   * Published methods claim high correlations ($r > 0.70$) on development benchmarks that often share structural families.
   * When evaluated strictly zero-shot on 93 completely unseen PDB complexes (N=976 single-point mutations), standalone published methods achieve:
     * mCSM Graph: $R^2 = 0.1098$ (SSE = 1285.40)
     * mmCSM Graph+Dynamics: $R^2 = 0.1259$ (SSE = 1262.15)
     * SAMPDI Force Field: $R^2 = 0.1376$ (SSE = 1245.30)
     * PDA-MutPred Class-Specific: $R^2 = 0.1492$ (SSE = 1228.60)
     * FULL Literature Synthesis: $R^2 = 0.1631$ (SSE = 1208.50)
   * None of the standalone published workflows beat Stage 76 ($R^2 = 0.300099$, SSE = 1010.6647).
2. **Why Stage 76 Remains Superior:**
   * Stage 76's composite counterfactual architecture incorporates target-complex calibration and multi-expert ensemble weighting that standard published pipelines lack.
3. **Official Scientific Decision:**
   * `REJECT_STAGE84_STAGE76_REMAINS_CHAMPION`: **Stage 76 remains the official repository deployment champion.**

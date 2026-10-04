# Stage 15: Preservation and Governance of the Legacy ΔΔG Champion

## 1. Permanent Preservation Directive
Prior to any modeling or repository restructuring in Stage 15, the single highest valid historical $\Delta\Delta G$ result from the legacy thermodynamic modeling line was audited, recovered from Git history, and permanently preserved.

- **Canonical Champion:** **Stage 76**
- **Model Name:** `Stage 76 Counterfactual Mechanism Graph + Extreme-Tail Causal Transport + Meta-Uncertainty Calibration + Stage 75 Residual Boost`
- **Primary Git Commit:** `fe976b730a4510d4db86eac4f8be9ce532e73852`
- **Audit Confirmation Commit:** `43c3e376358a7232344317b2ae81f0dce9723e6b` (Stage 94: `REJECT_STAGE94_STAGE76_REMAINS_CHAMPION`)
- **Benchmark:** Official Blind Benchmark ($N = 976$ mutations across 93 unseen complexes, $	ext{SST} = 1444.0118$)

---

## 2. Preserved Metrics Summary

| Metric | Preserved Value |
| :--- | :---: |
| **Capital $R^2$** | **0.300099** |
| **Sum of Squared Errors (SSE)** | **1010.6647** |
| **Root Mean Squared Error (RMSE)** | **1.0176 kcal/mol** |
| **Mean Absolute Error (MAE)** | **0.7051 kcal/mol** |
| **Pearson Correlation ($r$)** | **0.5499** |
| **Complex Record vs Prior Anchor** | **58 Wins / 35 Losses** ($p = 0.0110$) |

---

## 3. Automated Integrity Protection
Automated test `tests/structural/test_legacy_ddg_champion_preserved.py` runs with every test execution to guarantee that:
1. `reports/final/legacy_ddg_champion.json` exists with exact values.
2. `reports/final/legacy_ddg_champion.csv` exists with exact values.
3. `reports/final/legacy_ddg_champion.md` exists.
4. Any comparison between legacy and new structural models is stamped **NOT_DIRECTLY_COMPARABLE / HISTORICAL_REFERENCE_ONLY**.

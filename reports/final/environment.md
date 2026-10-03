# Computational Environment Specification & Software Dependencies

**Date:** 2026-10-04  
**Project:** Machine Learning Prediction of Mutation-Induced Structural Perturbations in Protein–DNA Interfaces  
**Lockfile Reference:** `requirements-lock.txt`  

---

## 1. Operating System & Platform

| Attribute | Specification |
|---|---|
| **Operating System** | Windows 11 Home / Pro (win32) |
| **Architecture** | x86_64 / AMD64 |
| **Python Runtime** | CPython 3.11.9 (tags/v3.11.9:de54cf5, MSC v.1938 64-bit) |
| **Shell Environment** | Windows PowerShell / Command Prompt |

---

## 2. Core Scientific Library Versions

The following package versions were used to generate, validate, and test all results reported in Stage 10 and Stage 11:

| Package | Version | Purpose in Pipeline |
|---|---|---|
| **Python** | `3.11.9` | Primary programming language runtime |
| **scikit-learn** | `1.9.1` | Regression (Huber, Ridge), classification (Random Forest, Logistic Regression), scaling, evaluation metrics |
| **SciPy** | `1.17.1` | Statistical significance, Spearman correlation, distance calculations (`cdist`) |
| **pandas** | `3.0.6` | Structured data manipulation, manifest parsing, CSV/Parquet I/O |
| **NumPy** | `2.4.6` | Vectorized numerical operations, array transformations, bootstrap resampling |
| **Matplotlib** | `3.11.2` | Publication figures, multi-panel layouts, ROC plots, identity heatmaps |
| **BioPython** | `1.88` | Pairwise global sequence alignment (`Bio.pairwise2`) for sequence identity auditing |
| **pyarrow** | `25.0.1` | High-performance Parquet dataset serialization |
| **pytest** | `9.1.1` | Automated integrity test suite execution |
| **networkx** | `3.6.1` | Connected-component graph clustering for complex split generation |
| **pyyaml** | `6.0.3` | Configuration management |
| **tqdm** | `4.70.1` | Progress monitoring for batch structural processing |

---

## 3. Reproduction Instructions

To install identical dependencies in a fresh Python 3.11 virtual environment:

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate   # Windows
# or: source .venv/bin/activate  # Linux/macOS

# Install pinned dependencies from lockfile
pip install -r requirements-lock.txt
```

To run the complete automated test suite and reproducibility pipeline:

```bash
# 1. Verify frozen benchmark integrity
pytest tests/structural/ -v

# 2. Validate all reported metric arithmetic
python scripts/structural/92_stage10_metric_report_validator.py

# 3. Reproduce canonical evaluations and generate final outputs
python scripts/reproduce_final_results.py
```

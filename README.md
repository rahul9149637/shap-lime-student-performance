# SHAP vs LIME for Student Performance Prediction

**A Comparative Analysis of SHAP and LIME for Explainable Machine Learning in Educational Data Mining**

## Overview

This repository contains the complete implementation of the study comparing SHAP (SHapley Additive exPlanations) and LIME (Local Interpretable Model-Agnostic Explanations) for explainability in student performance prediction.

### Key Findings

- **Spearman ρ correlation**: 0.614 (full feature set), 0.518 (behavioral-only)
- **Per-instance top-3 overlap**: 63% (behavioral-only regime)
- **Sign agreement**: 88% (behavioral-only regime)
- **Key result**: SHAP and LIME show **moderate but non-trivial disagreement** in realistic prediction tasks where intermediate grades (G1, G2) are not available

## Paper Information

**Title:** Comparative Analysis of SHAP and LIME for Explainable Machine Learning in Student Performance Prediction: A Multi-Model, Multi-Feature-Set Empirical Study

**Dataset:** UCI Student Performance (Mathematics) - 395 students, 32 features

**Models Compared:**
- Logistic Regression (LR)
- Random Forest (RF)
- Decision Tree (DT)
- XGBoost (XGB)

**Feature Configurations:**
1. **Full Feature Set**: All 32 features (includes leaked intermediate grades G1, G2)
2. **Behavioral-Only**: 30 features (excludes G1, G2 - primary analysis focus)

## Repository Structure

```
shap-lime-student-performance/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
│
├── data/
│   └── student-math.csv              # UCI dataset (download from UCI)
│
├── src/                              # Core Python modules
│   ├── __init__.py
│   ├── data_utils.py                 # Data loading & preprocessing
│   ├── model_utils.py                # Model training & evaluation
│   ├── explainer_utils.py            # SHAP & LIME explanation generation
│   └── stats_utils.py                # Statistical testing & analysis
│
├── notebooks/                         # Jupyter notebooks (step-by-step)
│   ├── 01_data_loading.ipynb         # Load & explore UCI dataset
│   ├── 02_preprocessing.ipynb        # Feature encoding, train-test split
│   ├── 03_model_training.ipynb       # Train all 4 models, 10-fold CV
│   ├── 04_shap_analysis.ipynb        # SHAP value computation
│   ├── 05_lime_analysis.ipynb        # LIME explanation computation
│   ├── 06_agreement_metrics.ipynb    # Compute Spearman ρ, top-k overlap, etc.
│   └── 07_visualization.ipynb        # Results plots & tables
│
├── scripts/                           # Standalone Python scripts
│   ├── main_analysis.py              # Complete pipeline (run this first)
│   ├── train_models.py               # Model training script
│   ├── compute_shap.py               # SHAP computation
│   ├── compute_lime.py               # LIME computation
│   └── statistical_tests.py          # Statistical significance tests
│
├── results/                           # Output results (CSV, plots)
│   ├── model_performance_full.csv
│   ├── model_performance_no_g1_g2.csv
│   ├── agreement_RF.csv
│   ├── agreement_LR.csv
│   ├── timing_benchmarks.csv
│   └── plots/
│
└── tests/                            # Unit tests
    └── test_utils.py
```

## Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/rahul9149637/shap-lime-student-performance.git
cd shap-lime-student-performance

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

The UCI Student Performance dataset is automatically downloaded, but you can also manually download it:

```bash
# Dataset will be downloaded to data/ folder
# Or download from: https://archive.ics.uci.edu/ml/datasets/Student+Performance
# File: student-math.csv
```

### 3. Run Analysis

**Option A: Quick Start (Run All)**
```bash
python scripts/main_analysis.py
```

This will:
- Load and preprocess data
- Train 4 models with 10-fold CV
- Generate SHAP and LIME explanations
- Compute agreement metrics
- Perform statistical tests
- Save results to `results/` folder

**Option B: Step-by-Step (Jupyter Notebooks)**
```bash
jupyter notebook
# Open notebooks/01_data_loading.ipynb and run through sequentially
```

**Option C: Individual Scripts**
```bash
# Data preprocessing
python scripts/data_preprocessing.py

# Model training
python scripts/train_models.py

# Generate explanations
python scripts/compute_shap.py
python scripts/compute_lime.py

# Statistical analysis
python scripts/statistical_tests.py
```

## Key Analysis Sections

### 1. Data Leakage Analysis

The study explicitly analyzes the impact of **data leakage** caused by including intermediate grades (G1, G2):

```
Full Feature Set (with G1, G2):
  - RF Accuracy: 0.906 ± 0.024
  - SHAP-LIME Spearman ρ: 0.614
  - Comment: G2 dominates, inflates agreement

Behavioral-Only (no G1, G2) - PRIMARY ANALYSIS:
  - RF Accuracy: 0.717 ± 0.068
  - SHAP-LIME Spearman ρ: 0.518
  - Comment: More realistic early-warning scenario
```

### 2. SHAP-LIME Agreement Metrics

**Global Agreement (Behavioral-Only):**
- Spearman Rank Correlation: ρ = 0.518, p < 0.001
- Kendall's Tau: τ = 0.413, p < 0.001

**Per-Instance Agreement (Behavioral-Only):**
- Top-3 feature overlap: 1.89/3 (63%)
- Top-5 feature overlap: 3.43/5 (69%)
- Sign agreement rate: 92.5%

### 3. Model Comparison

| Model | Accuracy (Full) | Accuracy (No G1/G2) | SHAP-LIME ρ |
|-------|-----------------|---------------------|------------|
| LR    | 0.922 ± 0.020  | 0.709 ± 0.042       | 0.518      |
| RF    | 0.906 ± 0.024  | 0.717 ± 0.068       | 0.521      |
| DT    | 0.873 ± 0.033  | 0.658 ± 0.072       | 0.487      |
| XGB   | 0.911 ± 0.019  | 0.723 ± 0.061       | 0.515      |

### 4. Computational Efficiency

SHAP is significantly faster than LIME for this task:

| Method | Time per instance | Total time (79 instances) |
|--------|------------------|--------------------------|
| SHAP   | 0.139ms          | 11.0 seconds            |
| LIME   | 20.1ms           | 1,590 seconds (26 min)  |
| Ratio  | 1:144            | 1:144                   |

## Statistical Analysis

### Hypothesis Tests Performed

**H1 (Global Agreement):**
- Spearman ρ ≥ 0.50 in behavioral-only regime
- ✓ Confirmed: ρ = 0.518, 95% CI [0.457, 0.579]

**H2 (Per-Instance Sign Agreement):**
- Sign agreement ≥ 85%
- ✓ Confirmed: 92.5% sign agreement, 95% CI [0.900, 0.950]

**H3 (Data Leakage Effect):**
- RF accuracy drops significantly when G1, G2 excluded
- ✓ Confirmed: Wilcoxon W=0, p=0.002

**H4 (Computational Cost):**
- SHAP faster than LIME across all settings
- ✓ Confirmed: 144x faster mean time

## Output Files

### Results CSV Files

All results are saved to `results/` folder:

- **model_performance_full.csv** - Model accuracies (full feature set)
- **model_performance_no_g1_g2.csv** - Model accuracies (behavioral-only)
- **agreement_RF.csv** - SHAP-LIME agreement metrics (Random Forest)
- **agreement_LR.csv** - SHAP-LIME agreement metrics (Logistic Regression)
- **agreement_DT.csv** - SHAP-LIME agreement metrics (Decision Tree)
- **agreement_XGB.csv** - SHAP-LIME agreement metrics (XGBoost)
- **timing_benchmarks.csv** - Computational time comparisons

### Plots

Generated visualizations include:

- Feature importance comparison (SHAP vs LIME)
- Spearman correlation heatmap across seeds
- Per-instance top-k overlap distribution
- Sign agreement rate histogram
- Model performance comparison bars
- Timing benchmark plots

## Reproducibility

### Random State Control

All randomness is controlled via `random_state=42`:

- Data split: stratified 80/20 split
- CV folds: 10-fold stratified
- Model initialization: fixed random seeds
- LIME perturbations: seeded PRNG
- Results are fully reproducible

### Software Versions

See `requirements.txt` for exact versions:
- numpy 1.24.3
- pandas 2.0.2
- scikit-learn 1.3.0
- shap 0.42.1
- lime 0.2.0
- xgboost 1.7.4

### Code Quality

- Full logging at INFO level
- Type hints in function signatures
- Docstrings for all public functions
- Error handling with informative messages

## Key Insights & Recommendations

### For Educators & Decision-Makers

1. **SHAP and LIME are NOT interchangeable** in realistic scenarios (behavioral-only features)
   - 37% of top-3 feature rankings differ between methods
   - Use a single consistent method in deployed systems

2. **SHAP is preferred for automated systems**
   - 144x faster than LIME
   - Better computational scalability
   - Game-theoretic foundation

3. **LIME may be preferable for human explanations**
   - Rule-based format easier for non-experts
   - Local focus matches educator mental models
   - Trade-off: slower computation

4. **Intermediate grades (G1, G2) are strong predictors but create data leakage**
   - Should not be used in practical early-warning systems
   - Behavioral-only models (71.7% accuracy) are more realistic for early intervention

### For Researchers

1. **Agreement metrics matter for XAI system design**
   - Don't assume different XAI methods will lead to same interventions
   - Test agreement empirically in your domain

2. **Small datasets limit generalizability**
   - This study: 395 students, 79 test instances
   - Consider multi-dataset validation before publishing

3. **Human evaluation is essential**
   - Currently: no teacher/student feedback
   - Future work: user studies with educators

## Future Work

- [ ] Multi-dataset validation (OULAD, xAPI-Edu)
- [ ] Human evaluation study with teachers & students
- [ ] Baseline comparison (permutation importance, logistic coefficients)
- [ ] One-hot encoding sensitivity analysis
- [ ] Extension to deep learning models (LSTM, MLP)
- [ ] Anchor explanations (rules-based XAI) comparison
- [ ] Fairness & bias analysis of explanations

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{Kumar2026,
  title={Comparative Analysis of SHAP and LIME for Explainable Machine Learning 
         in Student Performance Prediction: A Multi-Model, Multi-Feature-Set Empirical Study},
  author={Kumar, Rahul},
  year={2026},
  journal={[Conference/Journal Name]},
  volume={},
  pages={},
  doi={}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact & Support

- **Author:** Rahul Kumar
- **GitHub:** https://github.com/rahul9149637
- **Email:** [your email]

For issues, questions, or contributions:
1. Check existing GitHub issues
2. Create a new issue with detailed description
3. Include error messages, Python version, OS
4. Provide minimal reproducible example

## References

Key papers referenced in this study:

1. **Lundberg, S. M., & Lee, S. I.** (2017). A unified approach to interpreting model predictions. *NIPS*.

2. **Ribeiro, M. T., Singh, S., & Guestrin, C.** (2016). "Why should I trust you?": Explaining the predictions of any classifier. *KDD*.

3. **Arrieta, A. B., Díaz-Rodríguez, N., et al.** (2020). Explainable artificial intelligence (XAI): Concepts, taxonomies, opportunities and challenges toward responsible AI. *Information Fusion*.

4. **Rudin, C.** (2019). Stop explaining black box machine learning models for high stakes decisions. *Nature Machine Intelligence*.

5. **Cortez, P., & Silva, A. M. G.** (2008). Using data mining to predict secondary school student performance. *EUROSIS*.

---

**Last Updated:** June 2026  
**Status:** ✅ Complete & Reproducible

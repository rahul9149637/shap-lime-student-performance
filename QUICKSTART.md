# Quick Reference Guide

## 🚀 5-Minute Quick Start

```bash
# 1. Clone and setup
git clone https://github.com/rahul9149637/shap-lime-student-performance.git
cd shap-lime-student-performance
pip install -r requirements.txt

# 2. Run complete analysis
python scripts/main_analysis.py

# 3. Check results
ls results/
```

## 📂 File Organization

| Path | Purpose |
|------|---------|
| `src/` | Core Python modules (never modify unless extending) |
| `notebooks/` | Jupyter notebooks (start here for learning) |
| `scripts/` | Standalone scripts (run to reproduce results) |
| `results/` | Output files (CSVs, plots) |
| `data/` | Dataset folder (auto-downloaded) |

## 🔬 What Each Module Does

### `src/data_utils.py`
- Load UCI Student Performance dataset
- Preprocess features (LabelEncoder / one-hot)
- Create train-test splits
- Define feature subsets (full, no_g1_g2)

### `src/model_utils.py`
- Initialize models (LR, RF, DT, XGB)
- Train models with cross-validation
- Evaluate performance metrics

### `src/explainer_utils.py`
- Generate SHAP values (TreeExplainer, LinearExplainer)
- Compute LIME explanations
- Calculate agreement metrics (Spearman ρ, top-k overlap, sign agreement)

### `src/stats_utils.py`
- Paired t-tests, Wilcoxon tests, McNemar tests
- Confidence interval computation
- Robustness analysis across seeds

## 📊 Key Output Files

```
results/
├── model_performance_full.csv          # Model accuracies (all features)
├── model_performance_no_g1_g2.csv      # Model accuracies (behavioral only)
├── agreement_RF.csv                    # SHAP-LIME agreement (Random Forest)
├── agreement_LR.csv                    # SHAP-LIME agreement (Logistic Regression)
├── agreement_DT.csv                    # SHAP-LIME agreement (Decision Tree)
├── agreement_XGB.csv                   # SHAP-LIME agreement (XGBoost)
└── timing_benchmarks.csv               # Computation time comparisons
```

## 🎯 Key Results to Check

After running `main_analysis.py`:

1. **Model Performance:** Open `results/model_performance_*.csv`
   - Behavioral-only RF accuracy: ~0.717 (this is the realistic scenario)
   - Full feature set RF accuracy: ~0.906 (leaked data)

2. **SHAP-LIME Agreement:** Open `results/agreement_RF.csv`
   - Spearman ρ: ~0.518 (moderate, not perfect agreement)
   - Top-3 overlap: ~1.89/3 (63% agreement on top features)
   - Sign agreement: ~92.5% (but ranking differs)

3. **Leakage Effect:** Compare full vs no_g1_g2 accuracies
   - Accuracy drop: 0.906 → 0.717 (Wilcoxon p=0.002)

## 🔧 Customization

### Change Random Seed
```python
# In any script:
dataset = StudentPerformanceDataset(random_state=123)  # Change 42 to 123
```

### Change Feature Encoding
```python
# In src/data_utils.py:
X, y_binary, y = dataset.preprocess(encoding='onehot')  # Instead of 'label'
```

### Change LIME Parameters
```python
# In src/explainer_utils.py, compute_lime_explanations():
num_samples=2000  # Default is 1000
n_features=20     # Default is 32 (all features)
```

### Run Only Specific Models
```python
# In scripts/main_analysis.py:
models_dict = {'RF': final_models['RF']}  # Only Random Forest
```

## 📈 Interpreting Results

### Spearman ρ = 0.518
- **Interpretation:** Moderate agreement between SHAP and LIME
- **Meaning:** They somewhat agree on ranking, but not perfectly
- **Context:** This is the behavioral-only (realistic) scenario

### Top-3 Overlap = 1.89/3
- **Interpretation:** ~63% of top-3 features match
- **Meaning:** On 63% of test instances, SHAP and LIME agree on all 3 top features
- **Implication:** Educators cannot treat methods as interchangeable

### Sign Agreement = 92.5%
- **Interpretation:** 92.5% of features have same direction (positive/negative) effect
- **Meaning:** High directional agreement, but ranking may differ
- **Key insight:** Methods agree on which features help/hurt, but disagree on relative importance

## 🐛 Troubleshooting

### Error: "No module named 'shap'"
```bash
pip install --upgrade shap==0.42.1
```

### Error: "Could not load from URL"
```bash
# Manually download from:
# https://archive.ics.uci.edu/ml/datasets/Student+Performance
# Place student-math.csv in data/ folder
```

### LIME is very slow
- Expected: LIME takes ~20 seconds per instance
- For 79 instances: ~26 minutes total
- Normal behavior (use SHAP for faster results)

### Results don't match paper
- Ensure random_state=42 in all modules
- Check sklearn/shap/lime versions match requirements.txt
- Download fresh dataset (may have minor variations)

## 📚 Learning Resources

1. **SHAP:** https://github.com/slundberg/shap
2. **LIME:** https://github.com/marcotcr/lime
3. **UCI Dataset:** https://archive.ics.uci.edu/ml/datasets/Student+Performance

## 🤝 Contributing

Found a bug or want to improve? 

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -am 'Add feature'`
4. Push to branch: `git push origin feature/your-feature`
5. Submit pull request

## 📝 License

MIT License - see LICENSE file

## ✉️ Questions?

Open an issue on GitHub with:
- Python version: `python --version`
- OS: `Windows / Mac / Linux`
- Error message (full stack trace)
- What you were trying to do

---

**Pro Tip:** Start with `notebooks/01_data_loading.ipynb` to understand the data before diving into the code!

#!/usr/bin/env python
"""
Complete SHAP vs LIME Analysis Script
======================================

This script reproduces the full study:
1. Load and preprocess data
2. Train models (LR, RF, DT, XGB)
3. Generate SHAP explanations
4. Generate LIME explanations
5. Compute agreement metrics
6. Perform statistical tests
7. Generate results tables

Run: python main_analysis.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from src.data_utils import StudentPerformanceDataset, create_cv_folds
from src.model_utils import ModelTrainer
from src.explainer_utils import ExplainerManager, AgreementMetrics
from src.stats_utils import StatisticalTests, RobustnessAnalysis

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Run complete analysis pipeline."""
    
    logger.info("="*80)
    logger.info("SHAP vs LIME Student Performance Prediction Study")
    logger.info("="*80)
    os.makedirs('results', exist_ok=True)
    
    # ===== 1. LOAD AND PREPROCESS DATA =====
    logger.info("\n[1] LOADING AND PREPROCESSING DATA")
    logger.info("-" * 80)
    
    dataset = StudentPerformanceDataset(random_state=42)
    
    # Try to load from UCI, fallback to CSV
    data = dataset.load_from_uci(subject='math')
    if data is None:
        logger.info("Please download student-math.csv from UCI repository")
        logger.info("URL: https://archive.ics.uci.edu/ml/datasets/Student+Performance")
        return
    
    # Preprocess with LabelEncoder
    X, y_binary, y_continuous = dataset.preprocess(target_column='G3', encoding='label')
    
    # Create feature subsets
    feature_subsets = dataset.get_feature_subsets(X)
    logger.info(f"\nFeature subsets created:")
    for subset_name, X_subset in feature_subsets.items():
        logger.info(f"  {subset_name}: {X_subset.shape}")
    
    # Train-test split (stratified)
    X_train, X_test, y_train, y_test = dataset.train_test_split_stratified(X, y_binary)
    feature_names = dataset.feature_names
    
    # Create 10-fold CV folds
    cv_folds = create_cv_folds(X, y_binary, n_splits=10, random_state=42)
    
    # ===== 2. TRAIN MODELS =====
    logger.info("\n[2] TRAINING MODELS")
    logger.info("-" * 80)
    
    trainer = ModelTrainer(random_state=42)
    models_dict = trainer.get_models()
    
    logger.info(f"Training {len(models_dict)} models on {len(cv_folds)}-fold CV...")
    cv_results_full = trainer.train_and_evaluate_cv(
        models_dict, X, y_binary, cv_folds, 
        feature_subset_name='full'
    )
    
    summary_full = trainer.summarize_cv_results(cv_results_full)
    summary_full.to_csv('results/model_performance_full.csv')
    logger.info("Model performance saved to results/model_performance_full.csv")
    
    # Also train on G1+G2-excluded feature set
    if 'no_g1_g2' in feature_subsets:
        logger.info("\nTraining on G1+G2-excluded (behavioral-only) feature set...")
        X_no_g1_g2 = feature_subsets['no_g1_g2']
        cv_results_no_g1_g2 = trainer.train_and_evaluate_cv(
            models_dict, X_no_g1_g2, y_binary, cv_folds,
            feature_subset_name='no_g1_g2'
        )
        
        summary_no_g1_g2 = trainer.summarize_cv_results(cv_results_no_g1_g2)
        summary_no_g1_g2.to_csv('results/model_performance_no_g1_g2.csv')
        logger.info("Model performance (no G1/G2) saved to results/model_performance_no_g1_g2.csv")
    
    # ===== 3. GENERATE EXPLANATIONS (Using test set) =====
    logger.info("\n[3] GENERATING SHAP AND LIME EXPLANATIONS")
    logger.info("-" * 80)
    
    # Train a final model on full training set for explanations
    final_trainer = ModelTrainer(random_state=42)
    final_models = final_trainer.get_models()
    
    shap_values_dict = {}
    lime_weights_dict = {}
    agreement_results = {}
    
    for model_name, model in final_models.items():
        logger.info(f"\n--- Processing {model_name} ---")
        
        # Train
        model = final_trainer.train_model(model, X_train, y_train, model_name)
        
        # Get model type
        if 'LogisticRegression' in str(type(model)):
            model_type = 'lr'
        elif 'RandomForest' in str(type(model)):
            model_type = 'rf'
        elif 'DecisionTree' in str(type(model)):
            model_type = 'dt'
        elif 'XGB' in str(type(model)):
            model_type = 'xgb'
        else:
            model_type = 'rf'
        
        # Initialize explainer
        explainer = ExplainerManager(feature_names, random_state=42)
        
        # SHAP
        shap_vals = explainer.compute_shap_explanations(
            model, X_train, X_test, 
            model_type=model_type, 
            model_name=model_name
        )
        shap_values_dict[model_name] = shap_vals
        
        # LIME
        lime_vals = explainer.compute_lime_explanations(
            model, X_train, X_test,
            n_features=len(feature_names),
            num_samples=1000,
            model_name=model_name
        )
        lime_weights_dict[model_name] = lime_vals
        
        # Agreement analysis
        logger.info(f"\nComputing agreement metrics for {model_name}...")
        agreement = AgreementMetrics.summarize_agreement(shap_vals, lime_vals, feature_names)
        agreement_results[model_name] = agreement
    
    # ===== 4. SAVE RESULTS =====
    logger.info("\n[4] SAVING RESULTS")
    logger.info("-" * 80)
    
    for model_name, results_df in agreement_results.items():
        filename = f'results/agreement_{model_name}.csv'
        results_df.to_csv(filename, index=False)
        logger.info(f"Saved: {filename}")
    
    # ===== 5. STATISTICAL TESTS =====
    logger.info("\n[5] STATISTICAL SIGNIFICANCE TESTS")
    logger.info("-" * 80)
    
    # Paired t-test on model accuracies
    if 'LR' in cv_results_full and 'RF' in cv_results_full:
        lr_acc = [m['accuracy'] for m in cv_results_full['LR'].values()]
        rf_acc = [m['accuracy'] for m in cv_results_full['RF'].values()]
        
        ttest_result = StatisticalTests.paired_ttest(lr_acc, rf_acc, 'LR', 'RF')
    
    # Wilcoxon test on leakage effect
    if 'no_g1_g2' in feature_subsets:
        rf_full_acc = [m['accuracy'] for m in cv_results_full['RF'].values()]
        rf_no_g1g2_acc = [m['accuracy'] for m in cv_results_no_g1_g2['RF'].values()]
        
        wilcoxon_result = StatisticalTests.wilcoxon_test(
            rf_full_acc, rf_no_g1g2_acc,
            'Full features', 'G1+G2 excluded'
        )
    
    # ===== 6. FINAL SUMMARY =====
    logger.info("\n" + "="*80)
    logger.info("ANALYSIS COMPLETE")
    logger.info("="*80)
    logger.info("\nResults saved to:")
    logger.info("  - results/model_performance_full.csv")
    logger.info("  - results/model_performance_no_g1_g2.csv")
    logger.info("  - results/agreement_*.csv")
    logger.info("\nNext steps:")
    logger.info("  1. Review results in results/ folder")
    logger.info("  2. Run notebooks for detailed analysis")
    logger.info("  3. Generate visualizations")
    
    return {
        'cv_results_full': cv_results_full,
        'cv_results_no_g1_g2': cv_results_no_g1_g2 if 'no_g1_g2' in feature_subsets else None,
        'shap_values': shap_values_dict,
        'lime_weights': lime_weights_dict,
        'agreement': agreement_results,
        'feature_names': feature_names,
        'X_test': X_test,
        'y_test': y_test,
    }


if __name__ == '__main__':
    main()

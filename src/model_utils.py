"""
Model utilities for training and evaluation.
Supports Logistic Regression, Random Forest, Decision Tree, XGBoost.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train and evaluate multiple classification models."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}
    
    def get_models(self):
        """
        Initialize all models with standardized hyperparameters.
        
        Returns:
            dict: Model name -> model object
        """
        models = {
            'LR': LogisticRegression(
                max_iter=1000,
                random_state=self.random_state,
                solver='lbfgs'
            ),
            'RF': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=self.random_state,
                n_jobs=-1
            ),
            'DT': DecisionTreeClassifier(
                max_depth=8,
                random_state=self.random_state
            ),
            'XGB': XGBClassifier(
                n_estimators=100,
                max_depth=6,
                random_state=self.random_state,
                verbosity=0
            )
        }
        return models
    
    def train_model(self, model, X_train, y_train, model_name=''):
        """
        Train a single model.
        
        Args:
            model: sklearn model object
            X_train, y_train: Training data
            model_name: Name for logging
            
        Returns:
            Trained model
        """
        start_time = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_time
        
        logger.info(f"{model_name} trained in {train_time:.3f}s")
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name=''):
        """
        Evaluate model on test set.
        
        Returns:
            dict: Metrics
        """
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba)
        }
        
        logger.info(f"{model_name} - Accuracy: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}")
        
        return metrics
    
    def train_and_evaluate_cv(self, models_dict, X, y, cv_folds, feature_subset_name='full'):
        """
        Train and evaluate models using cross-validation.
        
        Args:
            models_dict: dict of models
            X, y: Full dataset
            cv_folds: List of (train_idx, test_idx) tuples
            feature_subset_name: Name of feature subset (for logging)
            
        Returns:
            dict: CV results {model_name: {fold_i: metrics}}
        """
        cv_results = {name: {} for name in models_dict.keys()}
        
        for fold_idx, (train_idx, test_idx) in enumerate(cv_folds):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            for model_name, model in models_dict.items():
                # Train
                trained_model = self.train_model(
                    model, X_train, y_train, 
                    f"{model_name} (fold {fold_idx+1}, {feature_subset_name})"
                )
                
                # Evaluate
                metrics = self.evaluate_model(
                    trained_model, X_test, y_test,
                    f"{model_name} (fold {fold_idx+1})"
                )
                
                cv_results[model_name][fold_idx] = metrics
                # Store the trained model for SHAP/LIME
                self.models[f"{model_name}_fold{fold_idx}"] = trained_model
        
        return cv_results
    
    @staticmethod
    def summarize_cv_results(cv_results):
        """
        Summarize cross-validation results.
        
        Returns:
            pd.DataFrame: Summary statistics
        """
        summary = {}
        
        for model_name, fold_metrics in cv_results.items():
            acc_values = [m['accuracy'] for m in fold_metrics.values()]
            f1_values = [m['f1'] for m in fold_metrics.values()]
            
            summary[model_name] = {
                'accuracy_mean': np.mean(acc_values),
                'accuracy_std': np.std(acc_values),
                'f1_mean': np.mean(f1_values),
                'f1_std': np.std(f1_values),
                'accuracy_ci_lower': np.mean(acc_values) - 1.96 * np.std(acc_values) / np.sqrt(len(acc_values)),
                'accuracy_ci_upper': np.mean(acc_values) + 1.96 * np.std(acc_values) / np.sqrt(len(acc_values)),
            }
        
        df_summary = pd.DataFrame(summary).T
        logger.info("\n" + str(df_summary))
        
        return df_summary

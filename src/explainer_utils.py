"""
SHAP and LIME explanation utilities.
Compute feature importance rankings and agreement metrics.
"""

import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
from scipy.stats import spearmanr, kendalltau
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExplainerManager:
    """Generate SHAP and LIME explanations."""
    
    def __init__(self, feature_names, random_state=42):
        self.feature_names = feature_names
        self.random_state = random_state
        self.shap_values = {}
        self.lime_weights = {}
    
    def compute_shap_explanations(self, model, X_background, X_test, model_type='rf', model_name=''):
        """
        Compute SHAP values.
        
        Args:
            model: Trained sklearn model
            X_background: Background data for SHAP (typically training set)
            X_test: Test instances to explain
            model_type: 'rf' (RandomForest), 'dt' (DecisionTree), 'lr' (LogisticRegression), 'xgb' (XGBoost)
            model_name: For logging
            
        Returns:
            shap_values (np.array): SHAP values shape (n_samples, n_features)
        """
        start_time = time.time()
        
        try:
            if model_type in ['rf', 'dt', 'xgb']:
                # Tree-based models use TreeExplainer (fast)
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_test)
                
                # Handle multi-class output (take class 1 for binary)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
            
            elif model_type == 'lr':
                # Logistic Regression uses LinearExplainer
                explainer = shap.LinearExplainer(model, X_background)
                shap_vals = explainer.shap_values(X_test)
                
                # Handle multi-class (take class 1 for binary)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
            
            else:
                raise ValueError(f"Unknown model_type: {model_type}")
            
            compute_time = time.time() - start_time
            logger.info(f"SHAP ({model_name}): {len(X_test)} instances in {compute_time:.3f}s")
            
            return np.array(shap_vals)
        
        except Exception as e:
            logger.error(f"Error computing SHAP: {e}")
            raise
    
    def compute_lime_explanations(self, model, X_background, X_test, n_features=32, num_samples=1000, model_name=''):
        """
        Compute LIME explanations.
        
        Args:
            model: Trained sklearn model
            X_background: Background data for LIME
            X_test: Test instances to explain
            n_features: Number of features to explain (32 = all)
            num_samples: Number of perturbations
            model_name: For logging
            
        Returns:
            lime_weights (np.array): LIME feature weights shape (n_samples, n_features)
        """
        start_time = time.time()
        
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_background.values if isinstance(X_background, pd.DataFrame) else X_background,
            feature_names=self.feature_names,
            class_names=['Fail', 'Pass'],
            mode='classification',
            random_state=self.random_state
        )
        
        lime_weights = np.zeros((len(X_test), len(self.feature_names)))
        
        for i, instance in enumerate(X_test.values if isinstance(X_test, pd.DataFrame) else X_test):
            exp = explainer.explain_instance(
                instance,
                model.predict_proba,
                num_features=n_features,
                num_samples=num_samples
            )
            
            # Extract weights for all features (0 if not in top n_features)
            weights_dict = dict(exp.as_list())
            for j, feat_name in enumerate(self.feature_names):
                # Find matching feature name
                matching_keys = [k for k in weights_dict.keys() if feat_name in k]
                if matching_keys:
                    lime_weights[i, j] = weights_dict[matching_keys[0]]
        
        compute_time = time.time() - start_time
        logger.info(f"LIME ({model_name}): {len(X_test)} instances in {compute_time:.3f}s")
        
        return lime_weights
    
    def compute_lime_sensitivity(self, model, X_background, X_test, num_samples_list=[100, 500, 1000, 2000, 5000], model_name=''):
        """
        Compute LIME explanations with varying num_samples.
        
        Returns:
            dict: {num_samples: lime_weights}
        """
        results = {}
        
        for num_samples in num_samples_list:
            start_time = time.time()
            weights = self.compute_lime_explanations(
                model, X_background, X_test, 
                num_samples=num_samples,
                model_name=f"{model_name} (num_samples={num_samples})"
            )
            compute_time = time.time() - start_time
            results[num_samples] = {
                'weights': weights,
                'time': compute_time
            }
        
        return results


class AgreementMetrics:
    """Compute SHAP-LIME agreement metrics."""
    
    @staticmethod
    def compute_global_correlation(shap_importance, lime_importance):
        """
        Compute Spearman correlation between global feature importances.
        
        Args:
            shap_importance: 1D array of mean absolute SHAP values
            lime_importance: 1D array of mean absolute LIME weights
            
        Returns:
            rho, p_value
        """
        rho, p_val = spearmanr(shap_importance, lime_importance)
        logger.info(f"Spearman ρ = {rho:.3f}, p-value = {p_val:.4f}")
        return rho, p_val
    
    @staticmethod
    def compute_kendall_tau(shap_importance, lime_importance):
        """Compute Kendall's tau correlation."""
        tau, p_val = kendalltau(shap_importance, lime_importance)
        logger.info(f"Kendall τ = {tau:.3f}, p-value = {p_val:.4f}")
        return tau, p_val
    
    @staticmethod
    def compute_top_k_overlap(shap_values, lime_values, k=3):
        """
        Compute per-instance top-k feature overlap.
        
        Returns:
            overlap_counts (1D array): Number of overlapping features per instance (0 to k)
        """
        n_samples = shap_values.shape[0]
        overlap_counts = np.zeros(n_samples)
        
        for i in range(n_samples):
            shap_top_k = set(np.argsort(np.abs(shap_values[i]))[-k:])
            lime_top_k = set(np.argsort(np.abs(lime_values[i]))[-k:])
            overlap = len(shap_top_k & lime_top_k)
            overlap_counts[i] = overlap
        
        logger.info(f"Top-{k} overlap: mean={np.mean(overlap_counts):.2f}, std={np.std(overlap_counts):.2f}")
        
        return overlap_counts
    
    @staticmethod
    def compute_sign_agreement(shap_values, lime_values):
        """
        Compute per-instance sign agreement rate.
        
        Returns:
            agreement_rates (1D array): Proportion of features with matching signs per instance
        """
        n_samples = shap_values.shape[0]
        n_features = shap_values.shape[1]
        agreement_rates = np.zeros(n_samples)
        
        for i in range(n_samples):
            shap_signs = np.sign(shap_values[i])
            lime_signs = np.sign(lime_values[i])
            agreement = np.sum(shap_signs == lime_signs) / n_features
            agreement_rates[i] = agreement
        
        logger.info(f"Sign agreement: mean={np.mean(agreement_rates):.3f}, std={np.std(agreement_rates):.3f}")
        
        return agreement_rates
    
    @staticmethod
    def compute_feature_importance(shap_values):
        """
        Compute global feature importance from SHAP/LIME values.
        
        Returns:
            importance (1D array): Mean absolute values per feature
        """
        importance = np.mean(np.abs(shap_values), axis=0)
        return importance
    
    @staticmethod
    def summarize_agreement(shap_values, lime_values, feature_names):
        """
        Generate comprehensive agreement summary.
        
        Returns:
            pd.DataFrame: Summary statistics
        """
        shap_imp = AgreementMetrics.compute_feature_importance(shap_values)
        lime_imp = AgreementMetrics.compute_feature_importance(lime_values)
        
        spearman_rho, spearman_p = AgreementMetrics.compute_global_correlation(shap_imp, lime_imp)
        kendall_tau, kendall_p = AgreementMetrics.compute_kendall_tau(shap_imp, lime_imp)
        
        top3_overlap = AgreementMetrics.compute_top_k_overlap(shap_values, lime_values, k=3)
        top5_overlap = AgreementMetrics.compute_top_k_overlap(shap_values, lime_values, k=5)
        sign_agree = AgreementMetrics.compute_sign_agreement(shap_values, lime_values)
        
        summary = {
            'metric': [
                'Spearman ρ', 'Spearman p-value',
                'Kendall τ', 'Kendall p-value',
                'Top-3 overlap (mean)', 'Top-3 overlap (std)',
                'Top-5 overlap (mean)', 'Top-5 overlap (std)',
                'Sign agreement (mean)', 'Sign agreement (std)'
            ],
            'value': [
                spearman_rho, spearman_p,
                kendall_tau, kendall_p,
                np.mean(top3_overlap), np.std(top3_overlap),
                np.mean(top5_overlap), np.std(top5_overlap),
                np.mean(sign_agree), np.std(sign_agree)
            ]
        }
        
        df = pd.DataFrame(summary)
        logger.info("\nAgreement Summary:\n" + str(df))
        
        return df

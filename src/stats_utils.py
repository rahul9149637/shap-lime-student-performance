"""
Statistical testing utilities.
Paired t-tests, Wilcoxon tests, confidence intervals, etc.
"""

import numpy as np
import pandas as pd
from scipy import stats
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StatisticalTests:
    """Perform statistical significance tests."""
    
    @staticmethod
    def paired_ttest(values1, values2, name1='Method 1', name2='Method 2', alpha=0.05):
        """
        Paired t-test comparing two methods across folds.
        
        Args:
            values1, values2: 1D arrays of CV fold results
            
        Returns:
            dict: t-statistic, p-value, interpretation
        """
        t_stat, p_val = stats.ttest_rel(values1, values2)
        
        result = {
            't_statistic': t_stat,
            'p_value': p_val,
            'df': len(values1) - 1,
            'significant': p_val < alpha,
            'mean_diff': np.mean(values1) - np.mean(values2),
        }
        
        logger.info(f"\nPaired t-test: {name1} vs {name2}")
        logger.info(f"t({result['df']}) = {t_stat:.3f}, p = {p_val:.4f}")
        logger.info(f"Mean difference: {result['mean_diff']:.4f}")
        logger.info(f"Significant at α=0.05: {result['significant']}")
        
        return result
    
    @staticmethod
    def wilcoxon_test(values1, values2, name1='Group 1', name2='Group 2', alpha=0.05):
        """
        Wilcoxon signed-rank test (non-parametric).
        
        Returns:
            dict: W-statistic, p-value, interpretation
        """
        w_stat, p_val = stats.wilcoxon(values1, values2)
        
        result = {
            'w_statistic': w_stat,
            'p_value': p_val,
            'significant': p_val < alpha,
            'median_diff': np.median(values1) - np.median(values2),
        }
        
        logger.info(f"\nWilcoxon signed-rank test: {name1} vs {name2}")
        logger.info(f"W = {w_stat}, p = {p_val:.4f}")
        logger.info(f"Median difference: {result['median_diff']:.4f}")
        logger.info(f"Significant at α=0.05: {result['significant']}")
        
        return result
    
    @staticmethod
    def mcnemar_test(agreement_table, alpha=0.05):
        """
        McNemar test for paired categorical data.
        
        Args:
            agreement_table: 2x2 contingency table [[agree_both, disagree_12],
                                                     [disagree_21, agree_neither]]
        
        Returns:
            dict: χ² statistic, p-value
        """
        # McNemar statistic: (b - c)^2 / (b + c)
        b = agreement_table[0, 1]  # Disagree: method1 yes, method2 no
        c = agreement_table[1, 0]  # Disagree: method1 no, method2 yes
        
        chi2 = (b - c) ** 2 / (b + c) if (b + c) > 0 else 0
        p_val = stats.chi2.sf(chi2, df=1)
        
        result = {
            'chi2_statistic': chi2,
            'p_value': p_val,
            'df': 1,
            'significant': p_val < alpha,
        }
        
        logger.info(f"\nMcNemar test:")
        logger.info(f"χ²(1) = {chi2:.3f}, p = {p_val:.4f}")
        logger.info(f"Significant at α=0.05: {result['significant']}")
        
        return result
    
    @staticmethod
    def confidence_interval_95(values, method='t'):
        """
        Compute 95% confidence interval.
        
        Args:
            values: 1D array of measurements
            method: 't' (t-distribution) or 'normal'
            
        Returns:
            (ci_lower, ci_upper, se)
        """
        mean = np.mean(values)
        se = np.std(values, ddof=1) / np.sqrt(len(values))
        
        if method == 't':
            t_crit = stats.t.ppf(0.975, df=len(values)-1)
        else:
            t_crit = 1.96
        
        ci_lower = mean - t_crit * se
        ci_upper = mean + t_crit * se
        
        return ci_lower, ci_upper, se
    
    @staticmethod
    def confidence_interval_correlation(values1, values2, method='fisher'):
        """
        Compute 95% CI for Spearman correlation using Fisher's Z-transformation.
        
        Args:
            values1, values2: 1D arrays
            method: 'fisher' or 't-distribution'
            
        Returns:
            (ci_lower, ci_upper, rho)
        """
        from scipy.stats import spearmanr
        
        rho, p_val = spearmanr(values1, values2)
        n = len(values1)
        
        if method == 'fisher':
            # Fisher Z-transformation
            z = 0.5 * np.log((1 + rho) / (1 - rho))
            se_z = 1 / np.sqrt(n - 3)
            z_crit = stats.norm.ppf(0.975)
            
            z_lower = z - z_crit * se_z
            z_upper = z + z_crit * se_z
            
            # Inverse transformation
            ci_lower = (np.exp(2 * z_lower) - 1) / (np.exp(2 * z_lower) + 1)
            ci_upper = (np.exp(2 * z_upper) - 1) / (np.exp(2 * z_upper) + 1)
        
        return ci_lower, ci_upper, rho
    
    @staticmethod
    def effect_size_cohens_d(group1, group2):
        """
        Compute Cohen's d effect size.
        
        Returns:
            d: Effect size (small ~0.2, medium ~0.5, large ~0.8)
        """
        n1, n2 = len(group1), len(group2)
        var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
        
        # Pooled standard deviation
        sp = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
        
        # Cohen's d
        d = (np.mean(group1) - np.mean(group2)) / sp
        
        return d


class RobustnessAnalysis:
    """Analyze robustness across multiple seeds."""
    
    @staticmethod
    def seed_stability_analysis(results_dict, metric_name='accuracy'):
        """
        Analyze stability across different random seeds.
        
        Args:
            results_dict: {seed: {fold: metric_value}}
            metric_name: Name of metric being analyzed
            
        Returns:
            pd.DataFrame: Stability summary
        """
        seed_values = {}
        
        for seed, fold_results in results_dict.items():
            values = [m[metric_name] for m in fold_results.values()]
            seed_values[seed] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
            }
        
        df = pd.DataFrame(seed_values).T
        
        logger.info(f"\nRobustness Analysis ({metric_name}):")
        logger.info(f"Mean across seeds: {df['mean'].mean():.4f}")
        logger.info(f"Std across seeds: {df['mean'].std():.4f}")
        logger.info(f"Range: [{df['mean'].min():.4f}, {df['mean'].max():.4f}]")
        logger.info("\n" + str(df))
        
        return df
    
    @staticmethod
    def generate_summary_table(results_dict, feature_names, metric_name='accuracy'):
        """
        Generate comprehensive summary table.
        
        Returns:
            pd.DataFrame: Summary with mean, std, CI
        """
        all_values = []
        
        for seed, fold_results in results_dict.items():
            values = [m[metric_name] for m in fold_results.values()]
            all_values.extend(values)
        
        mean = np.mean(all_values)
        std = np.std(all_values)
        ci_lower, ci_upper, _ = StatisticalTests.confidence_interval_95(all_values)
        
        summary = pd.DataFrame({
            'Metric': [metric_name],
            'Mean': [mean],
            'Std Dev': [std],
            '95% CI Lower': [ci_lower],
            '95% CI Upper': [ci_upper],
            'Min': [np.min(all_values)],
            'Max': [np.max(all_values)],
        })
        
        logger.info("\nSummary Table:")
        logger.info(str(summary))
        
        return summary

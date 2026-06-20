"""
SHAP vs LIME Student Performance Prediction
Explainable AI comparison study
"""

from .data_utils import StudentPerformanceDataset, create_cv_folds
from .model_utils import ModelTrainer
from .explainer_utils import ExplainerManager, AgreementMetrics
from .stats_utils import StatisticalTests, RobustnessAnalysis

__version__ = "1.0.0"
__author__ = "Rahul Kumar"

"""
Data utilities for SHAP vs LIME student performance prediction study.
Handles loading, preprocessing, and feature engineering.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


STUDENT_PERFORMANCE_COLUMNS = [
    'school', 'sex', 'age', 'address', 'famsize', 'Pstatus',
    'Medu', 'Fedu', 'Mjob', 'Fjob', 'reason', 'guardian',
    'traveltime', 'studytime', 'failures', 'schoolsup', 'famsup',
    'paid', 'activities', 'nursery', 'higher', 'internet',
    'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc',
    'health', 'absences', 'G1', 'G2', 'G3'
]


class StudentPerformanceDataset:
    """Load and preprocess UCI Student Performance Dataset."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.data = None
        self.encoders = {}
        self.feature_names = None
        
    def load_from_uci(self, subject='math'):
        """
        Load dataset from UCI repository or local CSV.
        
        Args:
            subject: 'math' or 'portuguese'
            
        Returns:
            pd.DataFrame: Raw dataset
        """
        url = f"https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student-{subject}.data"
        try:
            self.data = pd.read_csv(url, sep=';', header=None, names=STUDENT_PERFORMANCE_COLUMNS)
            logger.info(f"Loaded {subject} dataset: {self.data.shape}")
            return self.data
        except Exception as e:
            logger.error(f"Could not load from URL: {e}")
            logger.info("Please download manually from UCI repository")
            return None
    
    def load_from_csv(self, filepath):
        """Load dataset from local CSV file."""
        self.data = pd.read_csv(filepath, sep=';')

        # The UCI student performance files are distributed without headers.
        # If a caller saved the raw dataset to CSV, the first row may be
        # mistaken for column names unless we normalize it here.
        if 'G3' not in self.data.columns and self.data.shape[1] == len(STUDENT_PERFORMANCE_COLUMNS):
            self.data = pd.read_csv(filepath, sep=';', header=None, names=STUDENT_PERFORMANCE_COLUMNS)

        logger.info(f"Loaded dataset: {self.data.shape}")
        return self.data
    
    def preprocess(self, target_column='G3', encoding='label'):
        """
        Preprocess dataset: encode categoricals, separate features/target.
        
        Args:
            target_column: Name of target variable (G3 = final grade)
            encoding: 'label' or 'onehot' for categorical variables
            
        Returns:
            X (pd.DataFrame), y (pd.Series): Features and target
        """
        if self.data is None:
            raise ValueError("No data loaded")
        if target_column not in self.data.columns:
            raise ValueError(
                f"Target column '{target_column}' not found. "
                f"Available columns: {list(self.data.columns)}"
            )
        
        df = self.data.copy()
        
        # Identify categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        logger.info(f"Found {len(categorical_cols)} categorical features: {categorical_cols}")
        
        # Encode categorical variables
        if encoding == 'label':
            for col in categorical_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders[col] = le
                logger.info(f"LabelEncoded {col}: {len(le.classes_)} classes")
        
        elif encoding == 'onehot':
            df = pd.get_dummies(df, columns=categorical_cols, drop_first=False)
            logger.info(f"One-hot encoded {len(categorical_cols)} features")
        
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Binarize target: Pass (1) if G3 >= 10, Fail (0) otherwise
        y_binary = (y >= 10).astype(int)
        
        self.feature_names = X.columns.tolist()
        
        logger.info(f"Features shape: {X.shape}")
        logger.info(f"Target distribution: {y_binary.value_counts().to_dict()}")
        
        return X, y_binary, y
    
    def train_test_split_stratified(self, X, y, test_size=0.20, random_state=None):
        """
        Stratified train-test split.
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        if random_state is None:
            random_state = self.random_state
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            stratify=y,
            random_state=random_state
        )
        
        logger.info(f"Train set: {X_train.shape}, Test set: {X_test.shape}")
        logger.info(f"Train balance: {y_train.value_counts().to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_subsets(self, X):
        """
        Create feature subsets for analysis.
        
        Returns dict with:
            'full': All 32 features
            'no_g1_g2': Exclude G1, G2 (leaked features)
        """
        subsets = {
            'full': X.copy(),
        }
        
        # G1+G2 excluded (behavioral features only)
        if 'G1' in X.columns and 'G2' in X.columns:
            subsets['no_g1_g2'] = X.drop(columns=['G1', 'G2'])
            logger.info(f"Created 'no_g1_g2' subset: {subsets['no_g1_g2'].shape}")
        
        return subsets


def create_cv_folds(X, y, n_splits=10, random_state=42):
    """
    Create stratified k-fold cross-validation indices.
    
    Returns:
        List of (train_idx, test_idx) tuples
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = list(skf.split(X, y))
    logger.info(f"Created {n_splits}-fold stratified CV")
    return folds

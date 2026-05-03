"""
Feature engineering module for loan pricing pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


def engineer_features(df, target_col=None):
    df = df.copy()

    df['credit_band'] = pd.cut(df['credit_score'], bins=[0, 580, 670, 740, 800, 850],
                               labels=['deep_subprime', 'subprime', 'near_prime', 'prime', 'super_prime'])
    df['credit_band'] = df['credit_band'].astype(str)

    df['income_band'] = pd.cut(df['annual_income'], bins=[0, 30000, 50000, 80000, 120000, np.inf],
                               labels=['low', 'medium', 'good', 'high', 'very_high'])
    df['income_band'] = df['income_band'].astype(str)

    df['dti_level'] = pd.cut(df['debt_to_income'], bins=[-np.inf, 0.20, 0.35, 0.45, np.inf],
                             labels=['low', 'medium', 'high', 'very_high'])
    df['dti_level'] = df['dti_level'].astype(str)

    df['employment_stability'] = pd.cut(df['employment_years'], bins=[-np.inf, 1, 3, 7, np.inf],
                                        labels=['new', 'developing', 'stable', 'veteran'])
    df['employment_stability'] = df['employment_stability'].astype(str)

    df['score_x_income'] = df['credit_score'] * df['annual_income'] / 1e6
    df['score_x_dti'] = df['credit_score'] * df['debt_to_income']
    df['amount_to_income_ratio'] = df['loan_amount'] / (df['annual_income'] + 1)

    return df


def preprocess(X_train, X_test, y_train):
    """
    Fit preprocessor on train data, transform both train and test.
    Returns: X_train_pp, X_test_pp, feature_names, preprocessor
    """
    num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    cat_cols = [c for c in cat_cols if X_train[c].nunique() < 20]

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_cols)
    ])

    X_train_pp = preprocessor.fit_transform(X_train)
    X_test_pp = preprocessor.transform(X_test)
    feature_names = num_cols + list(preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols))

    return X_train_pp, X_test_pp, feature_names, preprocessor

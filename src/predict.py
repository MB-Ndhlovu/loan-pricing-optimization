"""
Inference script for loan pricing model.
"""

import joblib
import numpy as np


def load_artifacts(models_dir='models'):
    model = joblib.load(f'{models_dir}/pricing_model.pkl')
    scaler = joblib.load(f'{models_dir}/scaler.pkl')
    feature_names = joblib.load(f'{models_dir}/feature_names.pkl')
    return model, scaler, feature_names


def predict(borrower_profile, model, scaler, feature_names):
    """
    borrower_profile: dict with keys matching feature_names
    Returns: predicted loan amount and interest rate
    """
    # Build feature vector from dict
    # This is a simplified version — full impl would match column-by-column
    pass
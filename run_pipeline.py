"""
Loan Pricing Optimization Pipeline — Run Script
Multi-output regression: predict loan amount and interest rate.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import load_data
from src.features import engineer_features, preprocess
from src.train import train_and_evaluate, get_best_model, save_results


os.makedirs('models', exist_ok=True)
os.makedirs('reports', exist_ok=True)

print("=" * 60)
print("LOAN PRICING OPTIMIZATION PIPELINE")
print("=" * 60)

# [1] Load data
print("\n[1/7] Loading data...")
df = load_data()
print(f"   Dataset shape: {df.shape}")
print(f"   Loan amount: ${df['loan_amount'].min():,.0f} – ${df['loan_amount'].max():,.0f}")
print(f"   Interest rate: {df['interest_rate'].min():.2f}% – {df['interest_rate'].max():.2f}%")

# [2] Feature engineering
print("\n[2/7] Engineering features...")
df = engineer_features(df)
print(f"   Total features after engineering: {df.shape[1]}")

# [3] Train/Test split
print("\n[3/7] Splitting data...")
target_amount = 'loan_amount'
target_rate = 'interest_rate'

X = df.drop(columns=[target_amount, target_rate])
y_amount = df[target_amount]
y_rate = df[target_rate]

X_train, X_test, y_amount_train, y_amount_test = train_test_split(X, y_amount, test_size=0.25, random_state=42)
_, _, y_rate_train, y_rate_test = train_test_split(X, y_rate, test_size=0.25, random_state=42)
print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

# [4] Preprocess
print("\n[4/7] Preprocessing...")
X_train_pp, X_test_pp, feature_names, preprocessor = preprocess(X_train, X_test, y_amount_train)
print(f"   Processed feature count: {len(feature_names)}")

# [5] Train loan amount model
print("\n[5/7] Training loan amount model...")
amount_results, amount_models = train_and_evaluate(
    X_train_pp, X_test_pp, y_amount_train, y_amount_test, feature_names
)
best_amount_name = get_best_model(amount_results)
print(f"   Best: {best_amount_name} | R²={amount_results[best_amount_name]['r2']:.4f}")

# [6] Train interest rate model
print("\n[6/7] Training interest rate model...")
rate_results, rate_models = train_and_evaluate(
    X_train_pp, X_test_pp, y_rate_train, y_rate_test, feature_names
)
best_rate_name = get_best_model(rate_results)
print(f"   Best: {best_rate_name} | R²={rate_results[best_rate_name]['r2']:.4f}")

# [7] Save artifacts
best_amount_model = amount_models[best_amount_name]
best_rate_model = rate_models[best_rate_name]

joblib.dump(best_amount_model, 'models/loan_amount_model.pkl')
joblib.dump(best_rate_model, 'models/interest_rate_model.pkl')
joblib.dump(preprocessor, 'models/preprocessor.pkl')
joblib.dump(feature_names, 'models/feature_names.pkl')

all_results = {
    'loan_amount': {'best_model': best_amount_name, 'metrics': amount_results},
    'interest_rate': {'best_model': best_rate_name, 'metrics': rate_results},
}
with open('reports/pricing_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "=" * 60)
print("EXECUTION COMPLETE")
print("=" * 60)
print(f"\nLoan Amount — {best_amount_name}")
print(f"  R² Score   : {amount_results[best_amount_name]['r2']:.4f}")
print(f"  RMSE       : ${amount_results[best_amount_name]['rmse']:,.2f}")
print(f"  MAE        : ${amount_results[best_amount_name]['mae']:,.2f}")
print(f"\nInterest Rate — {best_rate_name}")
print(f"  R² Score   : {rate_results[best_rate_name]['r2']:.4f}")
print(f"  RMSE       : {rate_results[best_rate_name]['rmse']:.3f}%")
print(f"  MAE        : {rate_results[best_rate_name]['mae']:.3f}%")
print(f"\nArtifacts: models/*.pkl | reports/pricing_results.json")

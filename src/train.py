"""
Model training and evaluation for loan pricing regression.
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    results = {}

    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100

        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        results[name] = {
            'rmse': round(rmse, 4),
            'mae': round(mae, 4),
            'r2': round(r2, 4),
            'mape': round(mape, 2),
            'cv_r2_mean': round(cv_mean, 4),
            'cv_r2_std': round(cv_std, 4),
        }

        print(f"  {name}")
        print(f"    R²: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f} | MAPE: {mape:.2f}%")
        print(f"    CV R² (5-fold): {cv_mean:.4f} ± {cv_std:.4f}")
        print()

    return results, models


def get_best_model(results):
    return max(results, key=lambda k: results[k]['r2'])


def save_results(results, best_model_name, feature_names, out_path):
    out = {
        'best_model': best_model_name,
        'best_r2': results[best_model_name]['r2'],
        'metrics': results,
        'n_features': len(feature_names),
        'feature_names': feature_names,
    }
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    return out
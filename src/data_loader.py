"""
Data ingestion module for loan pricing pipeline.
"""

import pandas as pd
import numpy as np


def generate_synthetic_data(n=5000, seed=42):
    np.random.seed(seed)

    # Borrower profile features
    credit_score = np.random.randint(300, 850, n)
    annual_income = np.random.lognormal(10.8, 0.6, n)  # median ~50k
    employment_years = np.random.exponential(5, n).clip(0, 40)
    debt_to_income = np.random.beta(2, 8, n) * 0.55  # concentrated 0-0.40
    loan_purpose = np.random.choice(
        ['debt_consolidation', 'home_improvement', 'major_purchase', 'medical', 'other'],
        n, p=[0.35, 0.20, 0.15, 0.15, 0.15]
    )
    grade = np.random.choice(['A', 'B', 'C', 'D', 'E', 'F'], n, p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])
    home_ownership = np.random.choice(['rent', 'own', 'mortgage', 'other'], n, p=[0.30, 0.15, 0.50, 0.05])
    verified_income = np.random.choice([0, 1], n, p=[0.40, 0.60])
    delinq_2y = np.random.poisson(0.3, n).clip(0, 10)
    total_acc = np.random.randint(5, 100, n)
    pub_rec = np.random.poisson(0.1, n).clip(0, 10)

    # Derived features
    income_per_year_employed = annual_income / (employment_years + 0.5)

    # Risk-based pricing: credit score + DTI + grade drive amount and rate
    base_amount = 10000 + (credit_score - 300) * 25 + annual_income * 0.15
    risk_adjustment = (
        (12 - grade_ord(grade)) * 800
        + debt_to_income * 5000
        - (credit_score - 600) * 10
    )
    loan_amount = (base_amount + risk_adjustment + np.random.randn(n) * 1200).clip(1000, 40000).round(0)

    # Interest rate: driven by grade, credit score, DTI, loan amount
    base_rate = (
        5.5
        + (12 - grade_ord(grade)) * 1.2
        + (1 - credit_score / 850) * 8
        + debt_to_income * 6
        + (loan_amount > 25000) * 0.5
        + delinq_2y * 0.3
    )
    interest_rate = base_rate + np.random.randn(n) * 1.2
    interest_rate = interest_rate.clip(3.5, 28.0).round(2)

    df = pd.DataFrame({
        'credit_score': credit_score,
        'annual_income': annual_income.round(0),
        'employment_years': employment_years.round(1),
        'debt_to_income': debt_to_income.round(4),
        'loan_purpose': loan_purpose,
        'grade': grade,
        'home_ownership': home_ownership,
        'verified_income': verified_income,
        'delinq_2y': delinq_2y,
        'total_acc': total_acc,
        'pub_rec': pub_rec,
        'income_per_year_employed': income_per_year_employed.round(2),
        'loan_amount': loan_amount.astype(int),
        'interest_rate': interest_rate,
    })

    return df


def grade_ord(g):
    mapping = {'A': 7, 'B': 6, 'C': 5, 'D': 4, 'E': 3, 'F': 2}
    if isinstance(g, np.ndarray):
        return np.array([mapping[gi] for gi in g])
    return mapping[g]


def load_data():
    df = generate_synthetic_data(n=5000)
    return df


def train_test_split_custom(df, target_col, test_size=0.25):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    return X_train, X_test, y_train, y_test
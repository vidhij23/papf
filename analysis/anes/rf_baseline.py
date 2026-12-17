#!/usr/bin/env python3
"""Human feature-predictivity baseline (Section 3.1.1) for ANES 2024 Time Series."""
import pandas as pd
import numpy as np
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(OUT_DIR, 'psi_features.csv'))
feature_cols = [c for c in df.columns if c != 'vote_choice' and not c.startswith('demo_')]

X = df[feature_cols].values
y = df['vote_choice'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

test_acc = accuracy_score(y_test, rf.predict(X_test))
cv_scores = cross_val_score(rf, X, y, cv=5, scoring='accuracy')
random_baseline = 1.0 / df['vote_choice'].nunique()

w_H = dict(zip(feature_cols, rf.feature_importances_))
w_H_sorted = dict(sorted(w_H.items(), key=lambda kv: kv[1], reverse=True))

print("=" * 70)
print("HUMAN RF BASELINE (Section 3.1.1) — ANES 2024 Time Series (N={})".format(len(df)))
print("=" * 70)
print(f"Held-out test accuracy: {test_acc:.4f}")
print(f"5-fold CV accuracy:     {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print(f"Random baseline (1/3):  {random_baseline:.4f}")
print(f"Class distribution:     {pd.Series(y).value_counts().to_dict()}")
print()
print(f"{'Feature':<28} {'w_H (Gini importance)':>22}")
print("-" * 52)
for feat, imp in w_H_sorted.items():
    print(f"{feat:<28} {imp:>22.4f}")

results = {
    'n_respondents': len(df),
    'n_features_used': len(feature_cols),
    'n_features_in_paper_schema': 18,
    'missing_feature_categories': ['social_proof (unavailable)'],
    'proxy_feature_categories': ['all 5 moral foundations (ANES classic-battery proxies, not canonical MFQ)'],
    'sps_module_features_high_missingness': ['authority_foundation', 'loyalty_foundation', 'authority_deference'],
    'test_accuracy': float(test_acc),
    'cv_accuracy_mean': float(cv_scores.mean()),
    'cv_accuracy_std': float(cv_scores.std()),
    'random_baseline': float(random_baseline),
    'w_H': {k: float(v) for k, v in w_H_sorted.items()},
}
with open(os.path.join(OUT_DIR, 'rf_baseline_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved rf_baseline_results.json")

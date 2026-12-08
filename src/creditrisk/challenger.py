"""Gradient-boosting challenger model (LightGBM) with SHAP explanations.

Banks typically keep an interpretable logistic scorecard in production and run
an ML 'challenger' to measure how much predictive lift is being left on the
table. Monotone constraints keep the challenger's behaviour defensible.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES

# +1 = risk must rise with feature, -1 = risk must fall, 0 = unconstrained
MONOTONE = {
    "loan_amnt": 0, "term_months": 1, "emp_length": 0, "annual_inc": -1, "dti": 1,
    "delinq_2yrs": 1, "revol_util": 1, "total_acc": 0, "longest_credit_length": -1,
    "loan_to_income": 1,
}


def _prep(X):
    X = X[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype("category")
    return X


class Challenger:
    def __init__(self):
        mono = [MONOTONE.get(c, 0) for c in NUMERIC_FEATURES] + [0] * len(CATEGORICAL_FEATURES)
        self.model = lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
            monotone_constraints=mono, random_state=config.SEED, verbose=-1,
        )

    def fit(self, X_train, y_train, X_valid, y_valid):
        Xt, Xv = _prep(X_train), _prep(X_valid)
        cats = {c: Xt[c].cat.categories for c in CATEGORICAL_FEATURES}
        self._cats = cats
        self.model.fit(Xt, y_train, eval_X=(Xv,), eval_y=(y_valid,), eval_metric="auc",
                       callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def _align(self, X):
        X = _prep(X)
        for c, cats in self._cats.items():
            X[c] = pd.Categorical(X[c], categories=cats)
        return X

    def predict_pd(self, X):
        return self.model.predict_proba(self._align(X))[:, 1]

    def shap_values(self, X, n=5000):
        import shap
        Xs = self._align(X).sample(min(n, len(X)), random_state=config.SEED)
        sv = shap.TreeExplainer(self.model).shap_values(Xs)
        sv = sv[1] if isinstance(sv, list) else sv
        return sv, Xs

    def importance(self):
        return (pd.Series(self.model.booster_.feature_importance("gain"),
                          index=self.model.booster_.feature_name())
                .sort_values(ascending=False) / 1e3)

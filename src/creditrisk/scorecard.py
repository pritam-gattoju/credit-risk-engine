"""Logistic-regression application scorecard on WoE features.

Feature selection follows common bank practice:
  1. keep features with IV >= 0.02
  2. fit logit; drop the weakest feature whose coefficient has the wrong sign
     (WoE convention => every coefficient must be negative) or p-value > 0.05
  3. check multicollinearity with VIF
The fitted model is then scaled to a points-based scorecard.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config


class Scorecard:
    def __init__(self, binner, min_iv=0.02, max_p=0.05):
        self.binner = binner
        self.min_iv = min_iv
        self.max_p = max_p
        self.selection_log = []

    def fit(self, X_woe: pd.DataFrame, y):
        iv = self.binner.iv_summary().set_index("feature")["iv"]
        feats = [f for f in X_woe.columns if iv[f] >= self.min_iv]
        for f in X_woe.columns:
            if f not in feats:
                self.selection_log.append((f, f"dropped: IV {iv[f]:.4f} < {self.min_iv}"))
        y = np.asarray(y)
        while True:
            res = sm.Logit(y, sm.add_constant(X_woe[feats])).fit(disp=0)
            coefs, pvals = res.params.drop("const"), res.pvalues.drop("const")
            wrong = coefs[coefs > 0]
            weak = pvals[pvals > self.max_p]
            if len(wrong):
                f = wrong.index[np.argmax(pvals[wrong.index])]
                self.selection_log.append((f, "dropped: wrong coefficient sign (collinearity)"))
            elif len(weak):
                f = weak.idxmax()
                self.selection_log.append((f, f"dropped: p-value {weak.max():.3f}"))
            else:
                break
            feats.remove(f)
        self.features = feats
        self.model = res
        self._scale()
        return self

    # ------------------------------------------------------------- scoring
    def predict_pd(self, X_woe):
        return np.asarray(self.model.predict(sm.add_constant(X_woe[self.features], has_constant="add")))

    def _scale(self):
        self.factor = config.PDO / np.log(2)
        self.offset = config.BASE_SCORE - self.factor * np.log(config.BASE_ODDS)

    def score(self, X_woe):
        """Credit score: higher = safer. score = offset + factor * ln(good:bad odds)."""
        pd_ = np.clip(self.predict_pd(X_woe), 1e-6, 1 - 1e-6)
        return self.offset + self.factor * np.log((1 - pd_) / pd_)

    def points_table(self) -> pd.DataFrame:
        """Points per attribute - what a credit officer would actually use."""
        b0 = self.model.params["const"]
        n = len(self.features)
        rows = []
        for f in self.features:
            b = self.model.params[f]
            t = self.binner.binnings[f].table
            for attr, r in t.iterrows():
                pts = -(b * r["woe"] + b0 / n) * self.factor + self.offset / n
                rows.append({"feature": f, "attribute": attr, "share": r["share"],
                             "bad_rate": r["bad_rate"], "woe": r["woe"], "points": round(pts)})
        return pd.DataFrame(rows)

    def coefficient_table(self, X_woe) -> pd.DataFrame:
        Xc = sm.add_constant(X_woe[self.features])
        vif = [variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])]
        return pd.DataFrame({
            "coef": self.model.params[self.features],
            "std_err": self.model.bse[self.features],
            "p_value": self.model.pvalues[self.features],
            "VIF": vif,
            "IV": [self.binner.binnings[f].iv for f in self.features],
        }).sort_values("IV", ascending=False)

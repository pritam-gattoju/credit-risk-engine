"""Weight-of-Evidence binning and Information Value, implemented from scratch.

Conventions (standard in bank scorecards):
    WoE_i = ln( %Good_i / %Bad_i )   -> positive WoE = lower risk
    IV    = sum_i (%Good_i - %Bad_i) * WoE_i

Numeric variables are binned on quantiles, then adjacent bins are merged until
(a) every bin holds at least `min_share` of observations and
(b) the bad rate is monotonic in the variable - a regulatory expectation
    (SR 11-7 / model-risk reviewers ask for explainable, monotonic effects).
Missing values get their own bin.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SMOOTH = 0.5  # Laplace smoothing so empty cells do not produce infinite WoE


def _bin_stats(bin_labels, y):
    t = pd.DataFrame({"bin": bin_labels, "y": y}).groupby("bin", observed=False)["y"].agg(["count", "sum"])
    t.columns = ["n", "bad"]
    t["good"] = t["n"] - t["bad"]
    return t


def _woe_table(t, total_good, total_bad):
    t = t.copy()
    t["pct_good"] = (t["good"] + SMOOTH) / (total_good + SMOOTH * len(t))
    t["pct_bad"] = (t["bad"] + SMOOTH) / (total_bad + SMOOTH * len(t))
    t["woe"] = np.log(t["pct_good"] / t["pct_bad"])
    t["iv"] = (t["pct_good"] - t["pct_bad"]) * t["woe"]
    t["bad_rate"] = t["bad"] / t["n"].where(t["n"] > 0)
    t["share"] = t["n"] / t["n"].sum()
    return t


@dataclass
class FeatureBinning:
    name: str
    kind: str                      # "numeric" | "categorical"
    table: pd.DataFrame
    edges: np.ndarray = None       # numeric only
    missing_woe: float = 0.0
    mapping: dict = field(default_factory=dict)  # categorical: category -> group label

    @property
    def iv(self):
        return float(self.table["iv"].sum())


class WoEBinner:
    def __init__(self, max_bins=10, min_share=0.05, rare_share=0.01):
        self.max_bins = max_bins
        self.min_share = min_share
        self.rare_share = rare_share
        self.binnings: dict[str, FeatureBinning] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: pd.Series, numeric, categorical):
        y = np.asarray(y)
        self._tg, self._tb = (y == 0).sum(), (y == 1).sum()
        for c in numeric:
            self.binnings[c] = self._fit_numeric(c, X[c], y)
        for c in categorical:
            self.binnings[c] = self._fit_categorical(c, X[c], y)
        return self

    def _fit_numeric(self, name, x, y):
        x = pd.Series(x).reset_index(drop=True)
        miss = x.isna().to_numpy()
        xs, ys = x[~miss], y[~miss]
        uniq = np.unique(xs)
        if len(uniq) <= self.max_bins:      # discrete variable: one bin per value
            q = np.concatenate([[uniq[0]], (uniq[:-1] + uniq[1:]) / 2, [uniq[-1]]])
        else:
            q = np.unique(np.nanquantile(xs, np.linspace(0, 1, self.max_bins + 1)))
        edges = np.concatenate([[-np.inf], q[1:-1], [np.inf]])
        direction = np.sign(spearmanr(xs, ys).correlation) or 1.0

        while len(edges) > 2:
            t = _bin_stats(pd.cut(xs, edges, right=True, labels=False), ys)
            t = t.reindex(range(len(edges) - 1), fill_value=0)
            rate = (t["bad"] / t["n"].clip(lower=1)).to_numpy()
            share = (t["n"] / t["n"].sum()).to_numpy()
            # 1) too-small bins -> merge with the neighbour that has the closest bad rate
            small = np.where(share < self.min_share)[0]
            if len(small):
                i = small[0]
                if i == 0:
                    j = 1
                elif i == len(rate) - 1:
                    j = i - 1
                else:
                    j = i - 1 if abs(rate[i] - rate[i - 1]) <= abs(rate[i] - rate[i + 1]) else i + 1
                edges = np.delete(edges, max(i, j))
                continue
            # 2) monotonicity
            diffs = np.diff(rate) * direction
            bad = np.where(diffs < 0)[0]
            if len(bad):
                edges = np.delete(edges, bad[0] + 1)
                continue
            break

        labels = pd.cut(xs, edges, right=True)
        t = _bin_stats(labels, ys)
        if miss.any():
            mt = pd.DataFrame({"n": [miss.sum()], "bad": [y[miss].sum()]}, index=["Missing"])
            mt["good"] = mt["n"] - mt["bad"]
            t.index = t.index.astype(str)
            t = pd.concat([t, mt])
        else:
            t.index = t.index.astype(str)
        t = _woe_table(t, self._tg, self._tb)
        missing_woe = float(t.loc["Missing", "woe"]) if "Missing" in t.index else 0.0
        return FeatureBinning(name, "numeric", t, edges=edges, missing_woe=missing_woe)

    def _fit_categorical(self, name, x, y):
        x = pd.Series(x).fillna("MISSING").astype(str).reset_index(drop=True)
        share = x.value_counts(normalize=True)
        mapping = {c: (c if s >= self.rare_share else "OTHER_RARE") for c, s in share.items()}
        g = x.map(mapping)
        t = _woe_table(_bin_stats(g, y), self._tg, self._tb).sort_values("woe")
        return FeatureBinning(name, "categorical", t, mapping=mapping)

    # ------------------------------------------------------------ transform
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c, b in self.binnings.items():
            if b.kind == "numeric":
                idx = pd.cut(X[c], b.edges, right=True, labels=False)
                woe_vals = b.table.drop(index="Missing", errors="ignore")["woe"].to_numpy()
                w = pd.Series(np.nan, index=X.index)
                ok = idx.notna()
                w[ok] = woe_vals[idx[ok].astype(int)]
                out[c] = w.fillna(b.missing_woe)
            else:
                g = X[c].fillna("MISSING").astype(str).map(b.mapping).fillna("OTHER_RARE")
                out[c] = g.map(b.table["woe"]).fillna(0.0)
        return pd.DataFrame(out, index=X.index)

    def iv_summary(self) -> pd.DataFrame:
        s = pd.DataFrame({"feature": list(self.binnings),
                          "iv": [b.iv for b in self.binnings.values()],
                          "n_bins": [len(b.table) for b in self.binnings.values()]})
        s["strength"] = pd.cut(s["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                               labels=["Useless", "Weak", "Medium", "Strong", "Suspicious"])
        return s.sort_values("iv", ascending=False).reset_index(drop=True)

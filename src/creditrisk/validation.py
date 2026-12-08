"""Model-validation toolkit: discrimination, calibration and stability."""
import numpy as np
import pandas as pd
from scipy.stats import chi2, ks_2samp
from sklearn.metrics import brier_score_loss, roc_auc_score


def ks_stat(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return ks_2samp(p[y == 1], p[y == 0]).statistic


def discrimination(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p), "Brier": brier_score_loss(y, p)}


def bootstrap_auc_diff(y, p1, p2, n=500, seed=42):
    """95% CI for AUC(p2) - AUC(p1) via paired bootstrap."""
    rng = np.random.default_rng(seed)
    y, p1, p2 = map(np.asarray, (y, p1, p2))
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], p2[i]) - roc_auc_score(y[i], p1[i]))
    return np.mean(diffs), np.percentile(diffs, [2.5, 97.5])


def calibration_table(y, p, n_bins=10) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decile"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    t = d.groupby("decile", observed=True).agg(n=("y", "size"), predicted_pd=("p", "mean"),
                                               actual_dr=("y", "mean"), defaults=("y", "sum"))
    t["expected_defaults"] = t["predicted_pd"] * t["n"]
    return t


def hosmer_lemeshow(y, p, n_bins=10):
    t = calibration_table(y, p, n_bins)
    o, e, n = t["defaults"], t["expected_defaults"], t["n"]
    stat = (((o - e) ** 2) / (e * (1 - e / n))).sum()
    return stat, 1 - chi2.cdf(stat, n_bins - 2)


def psi(expected, actual, n_bins=10):
    """Population Stability Index. <0.10 stable, 0.10-0.25 monitor, >0.25 shift."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def gains_table(y, score, n_bins=10) -> pd.DataFrame:
    """Rank-ordering table by score decile (decile 1 = riskiest)."""
    d = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)})
    d["decile"] = pd.qcut(d["s"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    t = d.groupby("decile", observed=True).agg(min_score=("s", "min"), max_score=("s", "max"),
                                               n=("y", "size"), bads=("y", "sum"))
    t["bad_rate"] = t["bads"] / t["n"]
    t["cum_bad_capture"] = t["bads"].cumsum() / t["bads"].sum()
    t["cum_pop"] = t["n"].cumsum() / t["n"].sum()
    t["lift"] = t["bad_rate"] / (t["bads"].sum() / t["n"].sum())
    return t

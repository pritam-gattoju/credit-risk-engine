"""Credit-loss, capital and stress-testing engine.

    EL   = PD x LGD x EAD                      (CECL lifetime allowance)
    K    = Basel II/III IRB retail capital     (unexpected loss at 99.9%)
    Stress: one-factor Vasicek conditional PD  (systematic-factor scenarios)
    Monte Carlo: portfolio loss distribution   (VaR, Expected Shortfall)
    Strategy: risk-adjusted profit by approval cut-off
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config

DEFAULT_TIMING = 0.375  # expected default month as a fraction of term
                        # (defaults assumed uniform over the first 75% of the term)


# --------------------------------------------------------------------- loan economics
def balance_fraction(rate, term, month):
    """Outstanding principal / original principal after `month` payments."""
    r = np.asarray(rate) / 12.0
    g = (1 + r) ** np.asarray(term)
    return (g - (1 + r) ** np.asarray(month)) / (g - 1)


def avg_balance_fraction(rate, term, months):
    """Average outstanding fraction over the first `months` payments (vectorised)."""
    months = np.asarray(months)
    k = np.arange(0, 61)[None, :]
    mask = k < months[:, None]
    bal = balance_fraction(np.asarray(rate)[:, None], np.asarray(term)[:, None], k)
    return (bal * mask).sum(1) / mask.sum(1)


def loan_economics(df: pd.DataFrame) -> pd.DataFrame:
    """Lifetime P&L for each loan under the 'performs' and 'defaults' outcomes."""
    P, r, n = df["loan_amnt"].to_numpy(float), df["int_rate_dec"].to_numpy(), df["term_months"].to_numpy()
    inst = df["installment"].to_numpy()
    m_def = np.round(DEFAULT_TIMING * n).astype(int)
    carry = config.COST_OF_FUNDS + config.OPEX_RATE
    fee = config.ORIGINATION_FEE * P

    # performing loan
    int_perf = inst * n - P
    avgbal_perf = P * avg_balance_fraction(r, n, n)
    profit_perf = fee + int_perf - carry * avgbal_perf * n / 12

    # defaulting loan
    bal_def = P * balance_fraction(r, n, m_def)
    int_def = inst * m_def - (P - bal_def)
    avgbal_def = P * avg_balance_fraction(r, n, m_def)
    out = pd.DataFrame(index=df.index)
    out["ead"] = bal_def
    out["ead_factor"] = bal_def / P
    out["life_years"] = n / 12
    out["avg_balance"] = avgbal_perf
    out["profit_if_good"] = profit_perf
    out["profit_if_bad_ex_loss"] = fee + int_def - carry * avgbal_def * m_def / 12
    return out


# --------------------------------------------------------------------- PD conversions
def annualise_pd(pd_life, term_months):
    """Lifetime PD -> 12-month PD assuming a constant hazard over the default window."""
    window_yrs = 0.75 * np.asarray(term_months) / 12
    return 1 - (1 - np.asarray(pd_life)) ** (1 / window_yrs)


# --------------------------------------------------------------------- Basel IRB
def basel_retail_correlation(pd12):
    """Basel 'other retail' asset correlation (BCBS 2006, para 330)."""
    w = (1 - np.exp(-35 * pd12)) / (1 - np.exp(-35))
    return 0.03 * w + 0.16 * (1 - w)


def vasicek_conditional_pd(pd12, rho, q):
    """PD conditional on the systematic factor being at its q-th percentile (bad tail)."""
    pd12 = np.clip(pd12, 1e-6, 1 - 1e-6)
    return norm.cdf((norm.ppf(pd12) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho))


def basel_capital_k(pd12, lgd):
    """Capital requirement K per $ of EAD (no maturity adjustment for retail)."""
    rho = basel_retail_correlation(pd12)
    return lgd * (vasicek_conditional_pd(pd12, rho, config.CONFIDENCE) - pd12)


# --------------------------------------------------------------------- portfolio views
def build_portfolio(df, pd_life, score, bands):
    econ = loan_economics(df)
    p = df[["loan_amnt", "term_months", "int_rate", "bad_loan"]].copy()
    p["score"] = score
    p["risk_grade"] = pd.cut(score, bands["edges"], labels=bands["labels"])
    p["pd_lifetime"] = pd_life
    p["pd_12m"] = annualise_pd(pd_life, df["term_months"])
    p = pd.concat([p, econ], axis=1)
    p["lgd"] = config.LGD_BASE
    p["el_lifetime"] = p["pd_lifetime"] * p["lgd"] * p["ead"]
    p["k"] = basel_capital_k(p["pd_12m"].to_numpy(), config.LGD_DOWNTURN)
    p["capital"] = p["k"] * p["loan_amnt"]
    p["rwa"] = p["capital"] * 12.5
    # Expected lifetime profit and risk-adjusted profit (after capital charge)
    p["exp_profit"] = (1 - p["pd_lifetime"]) * p["profit_if_good"] + \
        p["pd_lifetime"] * (p["profit_if_bad_ex_loss"] - p["lgd"] * p["ead"])
    p["realised_profit"] = np.where(p["bad_loan"] == 1,
                                    p["profit_if_bad_ex_loss"] - p["lgd"] * p["ead"],
                                    p["profit_if_good"])
    cap_charge = config.HURDLE_RATE * p["k"] * p["avg_balance"] * p["life_years"]
    p["risk_adj_profit"] = p["exp_profit"] * (1 - config.TAX_RATE) - cap_charge
    p["raroc"] = (p["exp_profit"] * (1 - config.TAX_RATE) / p["life_years"]) / \
        (p["k"] * p["avg_balance"])
    return p


def make_risk_bands(train_scores, n=7):
    """Risk grades 1 (best) .. n (worst) from training-score quantiles."""
    q = np.quantile(train_scores, np.linspace(0, 1, n + 1))
    edges = np.concatenate([[-np.inf], q[1:-1], [np.inf]])
    labels = [f"RG{n - i}" for i in range(n)]  # low score -> RG7
    return {"edges": edges, "labels": labels}


def grade_summary(p: pd.DataFrame) -> pd.DataFrame:
    g = p.groupby("risk_grade", observed=True)
    t = pd.DataFrame({
        "loans": g.size(),
        "exposure_$m": g["loan_amnt"].sum() / 1e6,
        "avg_score": g["score"].mean(),
        "avg_int_rate_%": g["int_rate"].mean(),
        "predicted_pd_%": g["pd_lifetime"].mean() * 100,
        "actual_default_%": g["bad_loan"].mean() * 100,
        "pd_12m_%": g["pd_12m"].mean() * 100,
        "lifetime_EL_$m": g["el_lifetime"].sum() / 1e6,
        "basel_capital_$m": g["capital"].sum() / 1e6,
        "RWA_density_%": g["rwa"].sum() / g["loan_amnt"].sum() * 100,
        "exp_profit_$m": g["exp_profit"].sum() / 1e6,
        "realised_profit_$m": g["realised_profit"].sum() / 1e6,
    })
    t["EL_rate_%"] = t["lifetime_EL_$m"] / t["exposure_$m"] * 100
    t["RAROC_%"] = (g.apply(lambda d: (d["exp_profit"].sum() * (1 - config.TAX_RATE)) /
                            (d["k"] * d["avg_balance"] * d["life_years"]).sum(), include_groups=False) * 100)
    return t.sort_index(ascending=False)


# --------------------------------------------------------------------- stress testing
def stress_test(p: pd.DataFrame) -> pd.DataFrame:
    rho = basel_retail_correlation(p["pd_12m"].to_numpy())
    rows = []
    for name, q in config.SCENARIOS.items():
        lgd = config.LGD_BASE if q == 0.5 else config.LGD_DOWNTURN
        # q = 0.5 gives the median-economy PD, which sits slightly below the mean PD;
        # baseline therefore uses the unconditional (through-the-cycle) PD.
        pd12 = p["pd_12m"].to_numpy() if q == 0.5 else vasicek_conditional_pd(p["pd_12m"].to_numpy(), rho, q)
        mult = pd12 / p["pd_12m"].to_numpy()
        pd_life_s = np.minimum(p["pd_lifetime"].to_numpy() * mult, 1)
        loss12 = (pd12 * lgd * p["ead"]).sum()
        life = (pd_life_s * lgd * p["ead"]).sum()
        rows.append({"scenario": name, "factor_percentile": q,
                     "avg_pd_12m_%": np.average(pd12, weights=p["loan_amnt"]) * 100,
                     "lgd_%": lgd * 100,
                     "loss_12m_$m": loss12 / 1e6,
                     "lifetime_loss_$m": life / 1e6,
                     "lifetime_loss_rate_%": life / p["loan_amnt"].sum() * 100})
    t = pd.DataFrame(rows).set_index("scenario")
    t["lifetime_vs_baseline_$m"] = t["lifetime_loss_$m"] - t["lifetime_loss_$m"].iloc[0]
    t["12m_unexpected_loss_$m"] = t["loss_12m_$m"] - t["loss_12m_$m"].iloc[0]
    # Basel capital is a 1-year buffer, so compare it with the 1-year unexpected loss
    t["capital_coverage_x"] = p["capital"].sum() / 1e6 / t["12m_unexpected_loss_$m"].replace(0, np.nan)
    return t


def monte_carlo_losses(p: pd.DataFrame, n_sims=config.N_SIMULATIONS, n_buckets=60, seed=config.SEED):
    """One-factor Gaussian-copula simulation of 12-month portfolio credit losses.

    Loans are grouped into PD buckets; conditional on each systematic draw Z,
    defaults per bucket are Binomial(n_b, p_b(Z)). Exact for homogeneous buckets
    and orders of magnitude faster than loan-by-loan simulation.
    """
    rng = np.random.default_rng(seed)
    b = pd.qcut(p["pd_12m"].rank(method="first"), n_buckets, labels=False)
    g = p.groupby(b).agg(n=("pd_12m", "size"), pd=("pd_12m", "mean"), ead=("ead", "mean"))
    rho = basel_retail_correlation(g["pd"].to_numpy())
    z = rng.standard_normal(n_sims)
    cond = norm.cdf((norm.ppf(g["pd"].to_numpy())[None, :] - np.sqrt(rho)[None, :] * z[:, None])
                    / np.sqrt(1 - rho)[None, :])
    defaults = rng.binomial(g["n"].to_numpy()[None, :], cond)
    # LGD rises smoothly from base (median economy) to downturn (worst states): PD-LGD correlation
    severity = np.clip((norm.cdf(-z) - 0.5) / 0.5, 0, 1)
    lgd = config.LGD_BASE + (config.LGD_DOWNTURN - config.LGD_BASE) * severity
    losses = (defaults * g["ead"].to_numpy()[None, :]).sum(1) * lgd
    el = losses.mean()
    var = {lvl: np.quantile(losses, lvl) for lvl in (0.95, 0.99, 0.999)}
    es = losses[losses >= var[0.999]].mean()
    summary = {"Expected loss": el, "VaR 95%": var[0.95], "VaR 99%": var[0.99],
               "VaR 99.9%": var[0.999], "Expected shortfall 99.9%": es,
               "Economic capital (VaR99.9 - EL)": var[0.999] - el,
               "Basel IRB capital": p["capital"].sum()}
    return losses, pd.Series(summary) / 1e6


# --------------------------------------------------------------------- strategy
def cutoff_analysis(p: pd.DataFrame, steps=np.arange(0, 0.61, 0.02)) -> pd.DataFrame:
    """Decline the riskiest x% of applicants; compare expected vs realised outcomes."""
    s = p.sort_values("score")
    rows = []
    for d in steps:
        a = s.iloc[int(round(d * len(s))):]
        rows.append({"decline_rate_%": d * 100, "score_cutoff": a["score"].min(),
                     "approved": len(a), "volume_$m": a["loan_amnt"].sum() / 1e6,
                     "default_rate_%": a["bad_loan"].mean() * 100,
                     "exp_profit_$m": a["exp_profit"].sum() / 1e6,
                     "realised_profit_$m": a["realised_profit"].sum() / 1e6,
                     "risk_adj_profit_$m": a["risk_adj_profit"].sum() / 1e6,
                     "capital_$m": a["capital"].sum() / 1e6})
    return pd.DataFrame(rows)


def strategy_comparison(p: pd.DataFrame, best_cutoff_decline: float) -> pd.DataFrame:
    """Approve-all vs score cut-off vs price-aware (risk-adjusted-profit) decisioning."""
    s = p.sort_values("score")
    cut = s.iloc[int(round(best_cutoff_decline * len(s))):]
    strategies = {
        "Approve all (status quo)": p,
        f"Score cut-off (decline worst {best_cutoff_decline:.0%})": cut,
        "Price-aware: approve if risk-adjusted profit > 0": p[p["risk_adj_profit"] > 0],
    }
    rows = []
    for name, a in strategies.items():
        rows.append({"strategy": name, "approval_rate_%": len(a) / len(p) * 100,
                     "volume_$m": a["loan_amnt"].sum() / 1e6,
                     "default_rate_%": a["bad_loan"].mean() * 100,
                     "realised_profit_$m": a["realised_profit"].sum() / 1e6,
                     "capital_$m": a["capital"].sum() / 1e6,
                     "realised_ROC_%": a["realised_profit"].sum() * (1 - config.TAX_RATE) /
                         (a["k"] * a["avg_balance"] * a["life_years"]).sum() * 100})
    return pd.DataFrame(rows).set_index("strategy")


def breakeven_pricing(p: pd.DataFrame, target_raroc=config.HURDLE_RATE) -> pd.DataFrame:
    """Rate each risk grade must charge for its average loan to earn the hurdle RAROC.

    Solved numerically: bump the contractual rate until RAROC = target.
    """
    from scipy.optimize import brentq
    from .data import monthly_payment
    out = []
    for g, d in p.groupby("risk_grade", observed=True):
        row = d.mean(numeric_only=True)
        P, n, pdl = row["loan_amnt"], int(round(d["term_months"].mean() / 12)) * 12, row["pd_lifetime"]
        n = 36 if n < 48 else 60
        k = row["k"]

        def raroc(rate):
            one = pd.DataFrame({"loan_amnt": [P], "int_rate_dec": [rate], "term_months": [n],
                                "installment": [monthly_payment(P, rate, n)]})
            e = loan_economics(one).iloc[0]
            prof = (1 - pdl) * e["profit_if_good"] + pdl * (e["profit_if_bad_ex_loss"] - config.LGD_BASE * e["ead"])
            return prof * (1 - config.TAX_RATE) / e["life_years"] / (k * e["avg_balance"]) - target_raroc

        r = brentq(raroc, 0.001, 0.60)
        out.append({"risk_grade": g, "current_avg_rate_%": row["int_rate"],
                    "hurdle_rate_%": r * 100, "pricing_cushion_bps": (row["int_rate"] - r * 100) * 100})
    return pd.DataFrame(out).set_index("risk_grade").sort_index(ascending=False)

"""Macro 'satellite' model linking unemployment to consumer charge-offs, run through the
Federal Reserve's 2026 supervisory stress-test scenarios (DFAST/CCAR style).

Model (quarterly, 1991-2025, HAC standard errors):
    ln(CO_t) = a + rho * ln(CO_{t-1}) + beta * max(dU4_t, 0) + gamma * COVID_t
where dU4 is the 4-quarter change in unemployment. Only *rising* unemployment drives losses
(falling unemployment was not significant), and COVID-era stimulus quarters get a dummy
because charge-offs fell while unemployment spiked.

Projection: the Fed's 9-quarter horizon (2026Q1-2028Q1) under a constant-balance-sheet
assumption, as in DFAST. A management overlay, calibrated on how much the model under-predicted the
2008-10 recession, is applied to the stress increment.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from . import config

MACRO_DIR = config.ROOT / "data" / "macro"
HORIZON = 9  # DFAST projection quarters


def load_history():
    h = pd.read_csv(MACRO_DIR / "history_quarterly.csv")
    u, c = h["unemployment_rate"], h["consumer_chargeoff_rate"]
    h["lc"] = np.log(c)
    h["lc_lag"] = h["lc"].shift(1)
    h["du4"] = u - u.shift(4)
    h["du4p"] = h["du4"].clip(lower=0)
    h["covid"] = h["quarter"].between("2020Q2", "2021Q4").astype(int)
    return h


def load_scenarios():
    return pd.read_csv(MACRO_DIR / "fed_2026_scenarios.csv")


def fit(h=None):
    h = load_history() if h is None else h
    return smf.ols("lc ~ lc_lag + du4p + covid", h.dropna()).fit(cov_type="HAC", cov_kwds={"maxlags": 4})


def simulate(model, co0, u_hist, u_path):
    """Dynamic projection of the charge-off rate given an unemployment path.

    u_hist: the last 4 quarters of actual unemployment before the projection starts.
    """
    p = model.params
    u = list(u_hist) + list(u_path)
    lc, out = np.log(co0), []
    for i in range(len(u_path)):
        du4p = max(u[i + 4] - u[i], 0)
        lc = p["Intercept"] + p["lc_lag"] * lc + p["du4p"] * du4p
        out.append(np.exp(lc))
    return np.array(out)


def gfc_backtest(model, h=None, start="2007Q4", n=HORIZON):
    """Out-of-sample-style dynamic simulation through the 2008-10 recession."""
    h = load_history() if h is None else h
    i0 = h.index[h["quarter"] == start][0]
    sim = simulate(model, h.loc[i0, "consumer_chargeoff_rate"],
                   h.loc[i0 - 3:i0, "unemployment_rate"], h.loc[i0 + 1:i0 + n, "unemployment_rate"])
    t = pd.DataFrame({"quarter": h.loc[i0 + 1:i0 + n, "quarter"].to_numpy(),
                      "actual_%": h.loc[i0 + 1:i0 + n, "consumer_chargeoff_rate"].to_numpy(),
                      "model_%": sim})
    base = h.loc[i0, "consumer_chargeoff_rate"]
    overlay = (t["actual_%"] - base).sum() / (t["model_%"] - base).sum()
    return t, overlay


def project(model, overlay, h=None, sc=None):
    """Charge-off paths under the Fed baseline and severely adverse scenarios."""
    h = load_history() if h is None else h
    sc = load_scenarios() if sc is None else sc
    co0 = h["consumer_chargeoff_rate"].iloc[-1]
    u_hist = h["unemployment_rate"].iloc[-4:]
    base = simulate(model, co0, u_hist, sc["baseline_unemployment"])
    sev_raw = simulate(model, co0, u_hist, sc["severely_adverse_unemployment"])
    sev = base + overlay * (sev_raw - base)
    return pd.DataFrame({"quarter": sc["quarter"], "u_baseline": sc["baseline_unemployment"],
                         "u_severe": sc["severely_adverse_unemployment"], "co_baseline_%": base,
                         "co_severe_model_%": sev_raw, "co_severe_%": sev}), co0


def portfolio_losses(port, proj, co0):
    """9-quarter credit losses for the loan book under each Fed scenario.

    The book's own 12-month PD is scaled quarter by quarter by the projected charge-off
    rate relative to today's (jump-off) level; balances are held constant (DFAST convention).
    """
    p = proj.head(HORIZON)
    q_pd = port["pd_12m"].to_numpy()[:, None] / 4
    ead = port["ead"].to_numpy()[:, None]
    rows, quarterly = [], {}
    for name, col, ucol, lgd in [("Fed baseline", "co_baseline_%", "u_baseline", config.LGD_BASE),
                                 ("Fed severely adverse", "co_severe_%", "u_severe", config.LGD_DOWNTURN)]:
        mult = (p[col] / co0).to_numpy()[None, :]
        loss_q = (np.minimum(q_pd * mult, 1) * lgd * ead).sum(0)
        quarterly[name] = loss_q / 1e6
        rows.append({"scenario": name, "peak_unemployment_%": p[ucol].max(),
                     "peak_chargeoff_multiple_x": float(mult.max()),
                     "lgd_%": lgd * 100, "9q_loss_$m": loss_q.sum() / 1e6,
                     "9q_loss_rate_%": loss_q.sum() / port["loan_amnt"].sum() * 100})
    t = pd.DataFrame(rows).set_index("scenario")
    # Pre-provision net revenue: net interest spread on a constant balance sheet over 9 quarters
    spread = port["int_rate"].to_numpy() / 100 - config.COST_OF_FUNDS - config.OPEX_RATE
    t["9q_PPNR_$m"] = (spread * port["ead"].to_numpy()).sum() * HORIZON / 4 / 1e6
    t["9q_pre_tax_income_$m"] = t["9q_PPNR_$m"] - t["9q_loss_$m"]
    t["stress_increment_$m"] = t["9q_loss_$m"] - t["9q_loss_$m"].iloc[0]
    t["basel_capital_$m"] = port["capital"].sum() / 1e6
    t["capital_coverage_x"] = t["basel_capital_$m"] / t["stress_increment_$m"].replace(0, np.nan)
    # Capital remaining after absorbing any net loss (PPNR - losses) over the horizon
    t["capital_after_stress_$m"] = t["basel_capital_$m"] + t["9q_pre_tax_income_$m"].clip(upper=0)
    q = pd.DataFrame(quarterly, index=p["quarter"])
    return t, q

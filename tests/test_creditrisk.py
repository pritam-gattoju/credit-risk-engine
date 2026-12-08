import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from creditrisk import risk, validation, woe  # noqa: E402


def test_basel_capital_matches_hand_calculation():
    # PD 1%, LGD 45%, other-retail correlation -> K ~= 3.66% (worked by hand from BCBS formula)
    k = risk.basel_capital_k(np.array([0.01]), 0.45)[0]
    assert abs(k - 0.0366) < 1e-3


def test_retail_correlation_bounds():
    r = risk.basel_retail_correlation(np.array([0.0001, 0.5]))
    assert 0.159 < r[0] <= 0.16 and 0.03 <= r[1] < 0.031


def test_vasicek_median_below_mean_and_tail_above():
    pd12, rho = np.array([0.05]), np.array([0.05])
    assert risk.vasicek_conditional_pd(pd12, rho, 0.5)[0] < 0.05 < risk.vasicek_conditional_pd(pd12, rho, 0.99)[0]


def test_amortisation_balance_endpoints():
    assert np.isclose(risk.balance_fraction(0.12, 36, 0), 1.0)
    assert np.isclose(risk.balance_fraction(0.12, 36, 36), 0.0)


def test_psi_zero_for_identical_distributions():
    x = np.random.default_rng(0).normal(size=5000)
    assert validation.psi(x, x) < 1e-9


def test_woe_bins_are_monotonic_and_iv_positive():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 20000)
    y = (rng.uniform(size=x.size) < 0.05 + 0.3 * x).astype(int)
    b = woe.WoEBinner().fit(pd.DataFrame({"x": x}), y, ["x"], [])
    rates = b.binnings["x"].table["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) >= 0)
    assert b.binnings["x"].iv > 0.1


def test_macro_model_signs_and_fed_scenario_ordering():
    from creditrisk import macro
    m = macro.fit()
    assert m.params["du4p"] > 0 and 0 < m.params["lc_lag"] < 1 and m.rsquared > 0.9
    _, overlay = macro.gfc_backtest(m)
    proj, co0 = macro.project(m, overlay)
    assert proj["co_severe_%"].max() > proj["co_baseline_%"].max()
    assert proj["u_severe"].max() == 10.0

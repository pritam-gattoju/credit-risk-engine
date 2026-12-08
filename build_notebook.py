"""Generate and execute notebooks/credit_risk_analysis.ipynb (the narrated walkthrough)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Consumer Loan Credit Risk: PD Scorecard, Expected Loss, Basel Capital & Stress Testing

**Question:** For an unsecured consumer-lending book, can we (1) predict who defaults, (2) put a dollar figure on expected and
unexpected losses, (3) size the capital needed to survive a downturn, and (4) turn that into a better approval policy?

**Data:** 163,983 Lending Club loans (2007-2015 vintages, matured outcomes), 18.3% lifetime default rate.

| Step | Technique |
|---|---|
| 1 | Data cleaning, affordability features, fair-lending feature exclusions |
| 2 | Weight-of-Evidence binning with monotonic constraints, Information Value |
| 3 | Logistic-regression scorecard (champion) scaled to points |
| 4 | LightGBM challenger with monotone constraints + SHAP |
| 5 | Validation: AUC/Gini/KS, bootstrap CIs, Hosmer-Lemeshow, PSI, gains table |
| 6 | Expected loss (PD x LGD x EAD) from amortisation schedules, CECL-style lifetime allowance |
| 7 | Basel IRB retail capital, RWA |
| 8 | Vasicek macro stress scenarios + 50,000-path Monte Carlo (VaR, Expected Shortfall) |
| 8b | **Federal Reserve 2026 DFAST scenarios** via a macro satellite model (unemployment -> charge-offs) |
| 9 | Profitability, RAROC, break-even pricing, approval-strategy backtest |"""),
code("""import sys, warnings
sys.path.insert(0, '../src'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from IPython.display import Image, display
pd.set_option('display.float_format', '{:,.3f}'.format); pd.set_option('display.max_columns', 20)
from creditrisk import config, data, woe, scorecard, challenger, validation as val, risk, macro"""),
md("## 1. Data\nA 60/20/20 stratified split: train (fit), validation (early stopping for the challenger), test (every number reported below)."),
code("""df, train, valid, test = data.load_and_split()
y_tr, y_va, y_te = (d[config.TARGET] for d in (train, valid, test))
print(f"{len(df):,} loans | default rate {df.bad_loan.mean():.1%} | train {len(train):,} | valid {len(valid):,} | test {len(test):,}")
df.groupby('term_months').bad_loan.agg(['size','mean']).rename(columns={'size':'loans','mean':'default_rate'})"""),
md("""**Deliberate exclusions.** `int_rate` is the lender's own risk price - including it would just re-learn Lending Club's model,
so it is kept for the profitability step only. `addr_state` is excluded because geography can proxy for protected classes
(ECOA / Reg B fair-lending risk)."""),
md("## 2. Weight of Evidence & Information Value\nBinning is implemented from scratch (`src/creditrisk/woe.py`): quantile bins are merged until each holds >= 5% of loans and default rates are monotonic."),
code("""binner = woe.WoEBinner().fit(train, y_tr, data.NUMERIC_FEATURES, data.CATEGORICAL_FEATURES)
display(binner.iv_summary())
binner.binnings['loan_to_income'].table[['n','bad_rate','woe','iv']]"""),
code("display(Image('../reports/figures/01_information_value.png', width=600)); display(Image('../reports/figures/02_monotonic_binning_loan_to_income.png', width=650))"),
md("## 3. Champion: logistic scorecard\nFeatures with IV < 0.02 are dropped, then any feature with a wrong-signed coefficient or p > 0.05 is removed iteratively. VIFs confirm no multicollinearity."),
code("""X_tr, X_va, X_te = (binner.transform(d) for d in (train, valid, test))
sc = scorecard.Scorecard(binner).fit(X_tr, y_tr)
for f, why in sc.selection_log: print(f'{f:<24}{why}')
sc.coefficient_table(X_tr)"""),
md("Scaled to points (600 at 50:1 odds, 20 points to double the odds) - the format credit officers and adverse-action reason codes use:"),
code("sc.points_table().query(\"feature in ['term_months','revol_util']\")"),
md("## 4. Challenger: LightGBM with monotone constraints"),
code("""ch = challenger.Challenger().fit(train, y_tr, valid, y_va)
pd_sc, pd_ch = sc.predict_pd(X_te), ch.predict_pd(test)
print('trees used:', ch.model.best_iteration_)
display(Image('../reports/figures/05_shap_importance.png', width=600))"""),
md("## 5. Validation"),
code("""metrics = pd.DataFrame({'Scorecard': val.discrimination(y_te, pd_sc), 'LightGBM': val.discrimination(y_te, pd_ch)}).T
display(metrics)
gain, ci = val.bootstrap_auc_diff(y_te, pd_sc, pd_ch, n=300)
hl, hl_p = val.hosmer_lemeshow(y_te, pd_sc)
print(f'AUC uplift from challenger: {gain:+.4f} (95% CI {ci[0]:+.4f} to {ci[1]:+.4f})')
print(f'Hosmer-Lemeshow p-value: {hl_p:.2f}  (>0.05 = calibration not rejected)')
print(f'PSI train vs test score: {val.psi(sc.score(X_tr), sc.score(X_te)):.4f}  (<0.10 = stable)')
val.gains_table(y_te, sc.score(X_te))"""),
code("display(Image('../reports/figures/03_roc_curve.png', width=420)); display(Image('../reports/figures/04_calibration.png', width=600))"),
md("""**Reading the results.** Gini of 0.34 is in line with what application data *without a bureau score* can achieve on this book
(the FICO score is not in this dataset). The challenger's uplift is statistically significant but small (~1.5 AUC points), so
the transparent scorecard stays as champion - a typical model-risk-management call. The worst score decile defaults at about
2x the portfolio rate and the best at about 0.4x."""),
md("## 6. Expected loss, Basel capital and profitability by risk grade\nEAD comes from each loan's amortisation schedule at the expected default month; LGD 85% (unsecured)."),
code("""port = risk.build_portfolio(test, pd_sc, sc.score(X_te), risk.make_risk_bands(sc.score(X_tr)))
grades = risk.grade_summary(port); grades"""),
code("""print(f"Predicted lifetime EL: ${port.el_lifetime.sum()/1e6:,.1f}M  vs realised loss ${(port.bad_loan*port.lgd*port.ead).sum()/1e6:,.1f}M")
print(f"Basel IRB capital: ${port.capital.sum()/1e6:,.1f}M | RWA ${port.rwa.sum()/1e6:,.0f}M on ${port.loan_amnt.sum()/1e6:,.0f}M exposure")
display(Image('../reports/figures/06_risk_grades.png', width=650))"""),
md("## 7. Stress testing\nConditional PD from the one-factor Vasicek model; downturn LGD (92%) in stressed scenarios."),
code("display(risk.stress_test(port)); display(Image('../reports/figures/07_stress_test.png', width=650))"),
code("""losses, mc = risk.monte_carlo_losses(port)
display(mc.to_frame('$M')); display(Image('../reports/figures/08_loss_distribution.png', width=700))"""),
md("Basel capital ($50M) exceeds the Monte Carlo economic capital ($36M): the regulatory formula is conservative because it pairs supervisory correlations with downturn LGD."),
md("""## 7b. Federal Reserve 2026 supervisory scenarios (DFAST-style)
The percentile scenarios above are statistical. Regulators instead specify **macro paths**: the Fed's 2026 severely adverse
scenario takes unemployment from 4.5% to a 10% peak. To translate that into losses, a *satellite model* is fitted on 1991-2025
quarterly data linking the U.S. consumer-loan charge-off rate to unemployment:

$$\\ln(CO_t) = a + \\rho\\,\\ln(CO_{t-1}) + \\beta \\max(\\Delta_4 U_t, 0) + \\gamma\\,\\text{COVID}_t$$"""),
code("""hist = macro.load_history()
mm = macro.fit(hist)
print(mm.summary().tables[1]); print(f'R-squared: {mm.rsquared:.3f}')"""),
md("**Backtest through 2008-10.** A dynamic simulation from 2007Q4 under-predicts the crisis, a well-known weakness of models fitted mostly on benign years. Banks handle this with a documented *management overlay*, so the stress increment is scaled by the ratio of actual to modelled excess charge-offs over that 9-quarter window:"),
code("""gfc, overlay = macro.gfc_backtest(mm, hist)
display(gfc.round(2)); print(f'Overlay applied to the stress increment: {overlay:.2f}x')"""),
code("""proj, co0 = macro.project(mm, overlay, hist)
fed, fed_q = macro.portfolio_losses(port, proj, co0)
display(proj.head(9).round(2)); display(fed.T.round(2))
display(Image('../reports/figures/11_fed_scenarios.png', width=900)); display(Image('../reports/figures/12_fed_quarterly_losses.png', width=650))"""),
md("**Does the approval policy change the stress outcome?** Re-run the Fed scenario on the price-aware book:"),
code("""fed_pa, _ = macro.portfolio_losses(port[port.risk_adj_profit > 0], proj, co0)
pd.DataFrame({'Approve all': fed.loc['Fed severely adverse'], 'Price-aware policy': fed_pa.loc['Fed severely adverse']}).T[
    ['9q_loss_$m', '9q_PPNR_$m', '9q_pre_tax_income_$m', 'basel_capital_$m', 'capital_after_stress_$m']].round(1)"""),
md("## 8. Strategy: who should we approve?"),
code("""co = risk.cutoff_analysis(port)
best = co.loc[co['risk_adj_profit_$m'].idxmax(), 'decline_rate_%'] / 100
display(Image('../reports/figures/09_cutoff_analysis.png', width=650))
display(risk.strategy_comparison(port, best)); display(Image('../reports/figures/10_strategy_comparison.png', width=700))"""),
code("risk.breakeven_pricing(port)"),
md("""## 9. Conclusions

1. **The risk is already largely priced.** Because Lending Club's rates rise with risk, a pure score cut-off adds little: the
   risk-adjusted optimum declines only the worst ~2% of applicants.
2. **Price-aware decisioning is the real lever.** Approving only loans whose *rate* covers expected loss, funding, servicing
   and a 12% cost of capital keeps 66% of volume, retains about 88% of realised profit and lifts return on capital from about
   25% to about 33%, releasing roughly $18M of capital to redeploy.
3. **Losses are forecastable.** Predicted lifetime loss came within 2% of realised loss on unseen loans, and grade-level PDs track
   actual default rates within 0.6 percentage points.
4. **The book survives a 1-in-100-year one-year shock, but the Fed's 9-quarter scenario nearly exhausts its capital.** Basel capital covers about 2x
   the extra 12-month loss in the extreme percentile scenario. Under the Fed's 2026 severely adverse path, cumulative losses ($104M)
   outrun pre-provision revenue ($56M), consuming about 95% of capital, which argues for a stress capital buffer on top of Basel minimums.
5. **Better underwriting is also better capital planning.** Under the same Fed scenario, the price-aware book ends with about $14M of capital
   left versus about $2M for the approve-all book.

**Limitations:** no origination dates (so no out-of-time test and no vintage curves), no bureau score, and LGD and default timing are
assumptions (see `config.py`) rather than estimates from recovery data. Each of these is a named next step in the README.""")
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": "notebooks"}})
nbf.write(nb, "notebooks/credit_risk_analysis.ipynb")
print("notebook written")

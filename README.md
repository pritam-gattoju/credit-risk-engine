# Consumer Loan Credit Risk Engine
### PD scorecard · Expected loss (CECL) · Basel IRB capital · Fed 2026 stress test · Approval strategy

An end-to-end, bank-style credit risk framework built on **163,983 real Lending Club consumer loans**. It predicts who
defaults, turns those probabilities into dollar losses and regulatory capital, stress-tests the book under recession
scenarios (including the **Federal Reserve's 2026 supervisory stress test**), and ends with a **business recommendation**: a pricing-aware approval policy that lifts return on capital from
**24.8% to 32.6%**.

> ### ▶ [Open the live interactive dashboard](https://pritam-gattoju.github.io/credit-risk-engine/)
> Drag the recession severity, LGD and approval policy and watch losses, Basel capital and the Fed stress test recalculate.

> **Author:** Sai Pritam Gattoju · [LinkedIn](https://www.linkedin.com/in/pritamgattoju)
> **Stack:** Python (pandas, statsmodels, scikit-learn, LightGBM, SHAP, SciPy) · Excel (live-formula risk model)

---

## Executive summary

| | Result |
|---|---|
| **Portfolio analysed (hold-out)** | 32,797 loans · $429M exposure · 18.3% lifetime default rate |
| **Champion scorecard** | AUC 0.671 · Gini 0.34 · KS 0.25 · Hosmer-Lemeshow p = 0.82 · PSI 0.0005 |
| **LightGBM challenger** | AUC 0.685 (+1.5 pts, 95% CI +1.1 to +1.8) → scorecard kept for transparency |
| **Loss forecast accuracy** | Predicted lifetime loss **$49.2M** vs realised **$50.0M** (within 2%) |
| **Basel IRB capital** | **$50.2M** (RWA $628M, 146% RWA density) |
| **Monte Carlo (50,000 paths)** | EL $19.8M · VaR 99.9% $55.7M · Expected Shortfall $60.4M |
| **Extreme 1-in-100 stress** | Lifetime loss rises from 11.5% to 25.9%; capital still covers the extra 12-month loss **2.1x** |
| **Fed 2026 severely adverse (9 quarters)** | Unemployment to 10% → losses of **$104M** vs $56M pre-provision revenue; **95% of capital consumed** |
| **Recommended policy** | Price-aware approvals: keep 66% of volume and 88% of profit while using **36% less capital**, and it ends the Fed stress test with **6x more capital left** ($14.0M vs $2.3M) |

![Strategy comparison](reports/figures/10_strategy_comparison.png)

---

## The business question

A lender's credit team has four jobs, and this project does each one:

1. **Rank risk.** Who is likely to default? → *PD scorecard + ML challenger*
2. **Price risk.** What will this book lose? → *Expected loss = PD × LGD × EAD (CECL-style lifetime allowance)*
3. **Survive risk.** How much capital does it need, and does it hold up in a recession? → *Basel IRB capital, Vasicek stress test, Monte Carlo VaR, Fed 2026 DFAST scenarios*
4. **Profit from risk.** Who should we approve? → *RAROC, break-even pricing, cut-off and strategy backtest*

## Methodology

### 1. Data & feature design (`data.py`)
- 163,983 matured loans, 36- and 60-month terms; target `bad_loan` (charged off / defaulted).
- Engineered affordability features (loan-to-income) and contractual economics (annuity payment, amortisation).
- **Deliberate exclusions:** `int_rate` is the lender's own price, so using it would just re-learn Lending Club's
  model (it is kept as the revenue driver instead). `addr_state` is excluded because geography can proxy for protected classes under
  **ECOA / Reg B fair-lending** rules.

### 2. Weight-of-Evidence binning (`woe.py`, written from scratch)
- Quantile bins are merged until every bin holds ≥ 5% of loans **and** default rates are **monotonic**, as model-risk reviewers expect under SR 11-7.
- Information Value used for feature screening (IV < 0.02 dropped).

<p float="left">
  <img src="reports/figures/01_information_value.png" width="48%" />
  <img src="reports/figures/02_monotonic_binning_loan_to_income.png" width="48%" />
</p>

### 3. Champion: logistic-regression scorecard (`scorecard.py`)
- Stepwise removal of wrong-signed coefficients and p > 0.05; all VIFs < 1.4.
- Scaled to points (600 at 50:1 odds, PDO = 20), the format used for credit policy and adverse-action reason codes. The full
  points table is in `reports/tables/scorecard_points.csv`.
- Final drivers: loan term, annual income, DTI, revolving utilisation, loan-to-income, loan purpose, income verification.

### 4. Challenger: LightGBM (`challenger.py`)
- Monotone constraints (e.g. risk must rise with DTI) keep it explainable; early stopping on a validation set; SHAP attributions.
- **Champion/challenger decision:** the uplift is statistically significant but small, so the transparent scorecard stays in
  production and the challenger serves as a benchmark.

### 5. Validation (`validation.py`)
Discrimination (AUC, Gini, KS), calibration (decile backtest, Hosmer-Lemeshow), stability (PSI), rank-ordering (gains and lift
table), and a paired-bootstrap confidence interval on the AUC difference.

<p float="left">
  <img src="reports/figures/03_roc_curve.png" width="40%" />
  <img src="reports/figures/04_calibration.png" width="56%" />
</p>

### 6. Expected loss & Basel capital (`risk.py`)
- **EAD** comes from each loan's own amortisation schedule at the expected default month (avg. 67% of original principal).
- **LGD** is 85% base and 92% downturn (unsecured consumer).
- **Lifetime EL** follows a CECL-style approach; the **12-month PD** is derived with a constant-hazard conversion.
- **Basel II/III IRB "other retail"** uses the regulatory correlation function, capital K at 99.9%, and RWA = 12.5 × K × EAD.

![Risk grades](reports/figures/06_risk_grades.png)

| Risk grade | Avg rate | Predicted PD | Actual default | EL rate | RAROC |
|---|---|---|---|---|---|
| RG1 (best) | 10.4% | 7.1% | 7.0% | 3.9% | 30.6% |
| RG4 | 13.4% | 16.3% | 16.9% | 9.3% | 28.9% |
| RG7 (worst) | 17.6% | 36.2% | 35.9% | 22.5% | 19.1% |

### 7. Stress testing (`risk.py`)
- **Scenario analysis:** one-factor **Vasicek** conditional PD at the 90th, 96th and 99th percentiles of the systematic factor, with downturn LGD.
- **Monte Carlo:** 50,000 draws of a Gaussian-copula portfolio model with PD-LGD correlation. It reports VaR at 95, 99 and 99.9% and
  Expected Shortfall, and compares economic capital with Basel capital.

<p float="left">
  <img src="reports/figures/07_stress_test.png" width="48%" />
  <img src="reports/figures/08_loss_distribution.png" width="48%" />
</p>

| Scenario | 12m PD | Lifetime loss | Loss rate | Capital coverage |
|---|---|---|---|---|
| Baseline | 7.7% | $49M | 11.5% | – |
| Adverse (1-in-10) | 11.5% | $79M | 18.5% | 4.2x |
| Severe (1-in-25) | 13.5% | $93M | 21.6% | 2.9x |
| Extreme (1-in-100) | 16.2% | $111M | 25.9% | 2.1x |


### 7b. Federal Reserve 2026 supervisory stress test (`macro.py`)
This section shows how a DFAST/CCAR team translates the Fed's macro scenario into portfolio losses.
- **Scenarios:** the Fed's final 2026 **baseline** and **severely adverse** unemployment paths (peak 10% in 2027Q3), from
  the Federal Reserve Board's *2026 Stress Test Scenarios*, Tables 3.A and 4.A.
- **Satellite model:** a log-linear model of the U.S. consumer-loan charge-off rate (FRED `CORCACBS`) on its own lag, the 4-quarter rise in
  unemployment and a COVID-stimulus dummy, fitted on 140 quarters (1991–2025) with HAC standard errors. R² = 0.94, and every term has p < 0.001.
- **Model risk handled explicitly:** a dynamic backtest through 2008–10 shows the model under-predicts crisis charge-offs. A documented
  **management overlay** (2.6x on the stress increment, calibrated to that backtest) brings the projected peak to 2.8x today's
  charge-off rate, in line with the 2.9x seen in the financial crisis.
- **Projection:** 9 quarters (2026Q1–2028Q1) on a constant balance sheet, with pre-provision net revenue (PPNR) offsetting losses, following the DFAST conventions.

![Fed scenarios](reports/figures/11_fed_scenarios.png)

| Fed 2026 scenario | Peak unemployment | 9-qtr credit loss | 9-qtr PPNR | Pre-tax income | Capital left (of $50.2M) |
|---|---|---|---|---|---|
| Baseline | 4.6% | $41M | $56M | +$14M | $50.2M |
| Severely adverse | 10.0% | $104M | $56M | **–$48M** | **$2.3M** |
| Severely adverse, *price-aware book* | 10.0% | $63M | $45M | –$18M | **$14.0M** (of $32.3M) |

**Takeaway:** Basel minimum capital alone would barely survive the Fed's scenario, which is exactly why the Fed layers a
*stress capital buffer* on top. The price-aware approval policy is both more profitable and more resilient.

### 8. Strategy (`risk.py`)
- Loan-level lifetime P&L covers origination fee, interest, funding cost, servicing cost, credit loss, and a capital charge at a 12% hurdle.
- **Score cut-off curve:** because Lending Club already prices for risk, the risk-adjusted optimum declines only the worst ~2%.
- **Price-aware rule** (approve only if the *rate charged* clears risk-adjusted break-even) beats any score cut-off. It declines
  under-priced low-risk loans as well as risky ones.
- **Break-even pricing:** the minimum rate each grade needs to earn the hurdle RAROC. RG5 and RG7 have the thinnest cushions (93 and 121 bps).

![Cut-off analysis](reports/figures/09_cutoff_analysis.png)

## Excel model

`reports/Credit_Risk_Model.xlsx` rebuilds the loss and capital engine in **live Excel formulas** (`NORM.S.DIST` / `NORM.S.INV`
Basel and Vasicek math). Change LGD, the confidence level or a scenario's severity on the *Assumptions* tab and EL, capital, RWA and
stressed losses all reprice. It reconciles to the Python engine within 1%.

## Repository structure

```
├── data/raw/lending_club_loans.csv.gz   # 164k loans (public Lending Club data via H2O.ai demo repo)
├── data/macro/                          # FRED history + Fed 2026 scenario paths (see SOURCES.md)
├── src/creditrisk/
│   ├── config.py        # every assumption in one place
│   ├── data.py          # cleaning, feature engineering, split
│   ├── woe.py           # WoE / IV binning with monotonic merging (from scratch)
│   ├── scorecard.py     # logistic scorecard + points scaling
│   ├── challenger.py    # LightGBM + SHAP
│   ├── validation.py    # AUC/Gini/KS, HL test, PSI, gains, bootstrap
│   ├── risk.py          # EL, EAD, Basel IRB, Vasicek stress, Monte Carlo, RAROC, strategy
│   ├── macro.py         # Fed 2026 scenarios, charge-off satellite model, DFAST projection
│   └── plots.py
├── notebooks/credit_risk_analysis.ipynb # narrated walkthrough (executed)
├── reports/
│   ├── figures/                         # all charts
│   ├── tables/                          # every result as CSV
│   ├── results.json
│   └── Credit_Risk_Model.xlsx           # live-formula Excel model
├── docs/index.html                      # interactive dashboard (served by GitHub Pages)
├── tests/test_creditrisk.py             # unit tests (Basel formula checked against a hand calculation, etc.)
├── run_pipeline.py                      # reproduces everything in ~20 seconds
├── build_excel.py · build_notebook.py
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python run_pipeline.py          # models, tables, figures, results.json
python build_excel.py           # Excel model
python build_notebook.py        # re-executes the notebook
pytest -q                       # unit tests
```

## Limitations & next steps

- **No origination dates** in this extract, so there is no out-of-time validation or vintage loss curves. With dated data, the next steps are an OOT test and a
  survival (hazard) model for the timing of defaults.
- **No bureau score (FICO)**, which caps discrimination at around 0.34 Gini. Adding bureau attributes typically moves consumer scorecards to 0.45–0.60.
- **LGD, default timing and costs are assumptions** (see `config.py`), not estimates from recovery data. Each one is a single input that can be stress-tested.
- **The satellite model uses one macro driver** (unemployment) and industry-wide charge-offs. A fuller version would add real income and interest rates,
  fit to the lender's own loss history, and project balance run-off instead of a constant balance sheet.

---
*Macro data: FRED (UNRATE, CORCACBS) and the Federal Reserve Board's 2026 Stress Test Scenarios. Loan data: public Lending Club loan data (2007–2015) as distributed in H2O.ai's open-source `app-consumer-loan` demo repository. This is an independent educational project, not affiliated with Lending Club.*

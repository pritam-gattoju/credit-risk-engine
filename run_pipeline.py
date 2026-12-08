"""End-to-end pipeline: data -> PD models -> validation -> EL / capital -> stress -> strategy.

Usage:  python run_pipeline.py
Outputs land in reports/figures, reports/tables and reports/results.json.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd

from creditrisk import challenger, config, data, macro, plots, risk, scorecard, validation as val
from creditrisk import woe


def run(verbose=True):
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data ---------------------------------------------------------------
    df, train, valid, test = data.load_and_split()
    y_tr, y_va, y_te = train[config.TARGET], valid[config.TARGET], test[config.TARGET]
    log(f"Loans: {len(df):,} | default rate {df[config.TARGET].mean():.1%} | "
        f"train/valid/test {len(train):,}/{len(valid):,}/{len(test):,}")

    # 2. WoE binning + scorecard (champion) --------------------------------
    binner = woe.WoEBinner().fit(train, y_tr, data.NUMERIC_FEATURES, data.CATEGORICAL_FEATURES)
    iv = binner.iv_summary()
    X_tr, X_va, X_te = (binner.transform(d) for d in (train, valid, test))
    sc = scorecard.Scorecard(binner).fit(X_tr, y_tr)
    pd_sc = sc.predict_pd(X_te)
    score_tr, score_te = sc.score(X_tr), sc.score(X_te)

    # 3. LightGBM challenger -----------------------------------------------
    ch = challenger.Challenger().fit(train, y_tr, valid, y_va)
    pd_ch = ch.predict_pd(test)

    # 4. Validation ---------------------------------------------------------
    metrics = pd.DataFrame({
        "Scorecard (champion)": val.discrimination(y_te, pd_sc),
        "LightGBM (challenger)": val.discrimination(y_te, pd_ch),
    }).T
    metrics["Train AUC"] = [val.discrimination(y_tr, sc.predict_pd(X_tr))["AUC"],
                            val.discrimination(y_tr, ch.predict_pd(train))["AUC"]]
    auc_gain, auc_ci = val.bootstrap_auc_diff(y_te, pd_sc, pd_ch, n=300)
    hl_stat, hl_p = val.hosmer_lemeshow(y_te, pd_sc)
    psi = val.psi(score_tr, score_te)
    cal = val.calibration_table(y_te, pd_sc)
    gains = val.gains_table(y_te, score_te)
    log(metrics.round(3).to_string())

    # 5. Portfolio risk ----------------------------------------------------
    bands = risk.make_risk_bands(score_tr)
    port = risk.build_portfolio(test, pd_sc, score_te, bands)
    grades = risk.grade_summary(port)
    stress = risk.stress_test(port)
    losses, mc = risk.monte_carlo_losses(port)
    cutoffs = risk.cutoff_analysis(port)
    best = cutoffs.loc[cutoffs["risk_adj_profit_$m"].idxmax(), "decline_rate_%"] / 100
    strategies = risk.strategy_comparison(port, best)
    pricing = risk.breakeven_pricing(port)

    # 5b. Fed 2026 supervisory scenarios via macro satellite model --------------
    hist = macro.load_history()
    macro_model = macro.fit(hist)
    gfc, overlay = macro.gfc_backtest(macro_model, hist)
    proj, co0 = macro.project(macro_model, overlay, hist)
    fed, fed_q = macro.portfolio_losses(port, proj, co0)
    fed_pa, _ = macro.portfolio_losses(port[port["risk_adj_profit"] > 0], proj, co0)
    fed_policy = pd.DataFrame({"Approve all": fed.loc["Fed severely adverse"],
                               "Price-aware policy": fed_pa.loc["Fed severely adverse"]}).T
    macro_coefs = pd.DataFrame({"coef": macro_model.params, "std_err": macro_model.bse,
                                "p_value": macro_model.pvalues})

    # 6. Save tables ------------------------------------------------------
    tables = {"information_value": iv, "model_metrics": metrics, "coefficients": sc.coefficient_table(X_tr),
              "scorecard_points": sc.points_table(), "calibration": cal, "gains_table": gains,
              "risk_grades": grades, "stress_test": stress, "monte_carlo": mc.to_frame("$m"),
              "cutoff_analysis": cutoffs, "strategy_comparison": strategies, "breakeven_pricing": pricing,
              "macro_model_coefficients": macro_coefs, "macro_gfc_backtest": gfc, "fed_projection": proj,
              "fed_stress_results": fed, "fed_quarterly_losses": fed_q, "fed_stress_by_policy": fed_policy}
    for name, t in tables.items():
        t.to_csv(config.TABLE_DIR / f"{name}.csv")

    # 7. Figures ----------------------------------------------------------
    plots.iv_chart(iv)
    plots.woe_chart(binner.binnings["loan_to_income"], "Default rate by loan-to-income bin (monotonic WoE binning)")
    plots.roc_chart(y_te, {"Scorecard": pd_sc, "LightGBM": pd_ch})
    plots.calibration_chart(cal)
    sv, Xs = ch.shap_values(test)
    plots.shap_chart(sv, Xs)
    plots.grade_chart(grades)
    plots.stress_chart(stress)
    plots.loss_distribution_chart(losses, mc)
    plots.cutoff_chart(cutoffs)
    plots.strategy_chart(strategies)
    plots.fed_scenario_chart(hist, proj, gfc)
    plots.fed_loss_chart(fed_q, fed)

    results = {
        "n_loans": len(df), "default_rate": float(df[config.TARGET].mean()),
        "test_exposure_$m": float(port["loan_amnt"].sum() / 1e6),
        "scorecard_auc": float(metrics.iloc[0]["AUC"]), "scorecard_gini": float(metrics.iloc[0]["Gini"]),
        "scorecard_ks": float(metrics.iloc[0]["KS"]),
        "challenger_auc": float(metrics.iloc[1]["AUC"]), "challenger_gini": float(metrics.iloc[1]["Gini"]),
        "auc_gain": float(auc_gain), "auc_gain_ci": [float(x) for x in auc_ci],
        "hosmer_lemeshow_p": float(hl_p), "psi_train_test": psi,
        "predicted_lifetime_el_$m": float(port["el_lifetime"].sum() / 1e6),
        "realised_lifetime_loss_$m": float((port["bad_loan"] * port["lgd"] * port["ead"]).sum() / 1e6),
        "basel_capital_$m": float(port["capital"].sum() / 1e6),
        "rwa_$m": float(port["rwa"].sum() / 1e6),
        "mc": mc.round(3).to_dict(),
        "macro_r2": float(macro_model.rsquared), "macro_overlay": float(overlay),
        "fed": fed.round(3).to_dict(orient="index"), "fed_by_policy": fed_policy.round(3).to_dict(orient="index"), "best_decline_rate": float(best),
        "features_in_scorecard": sc.features, "runtime_s": round(time.time() - t0, 1),
    }
    (config.ROOT / "reports" / "results.json").write_text(json.dumps(results, indent=2))
    log(json.dumps(results, indent=2))
    return locals()


if __name__ == "__main__":
    run()

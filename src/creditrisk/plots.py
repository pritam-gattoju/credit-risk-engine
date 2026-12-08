"""Consistent chart styling for every figure in the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from . import config

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RED, GREY_TEXT, INK, GRID = "#dc3c3d", "#666666", "#191919", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GRID, "axes.labelcolor": GREY_TEXT, "xtick.color": GREY_TEXT,
    "ytick.color": GREY_TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "text.color": INK, "legend.frameon": False,
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / name)
    plt.close(fig)


def iv_chart(iv):
    iv = iv.sort_values("iv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = [BLUE if v >= 0.02 else "#b6d5f8" for v in iv["iv"]]
    ax.barh(iv["feature"], iv["iv"], color=colors, height=0.6)
    ax.axvline(0.02, color=GREY_TEXT, lw=1, ls="--")
    ax.text(0.021, -0.9, "IV = 0.02 selection threshold", color=GREY_TEXT, fontsize=8)
    ax.set_title("Information Value by feature")
    ax.set_xlabel("Information Value")
    ax.grid(axis="y", visible=False)
    _save(fig, "01_information_value.png")


def woe_chart(binning, title):
    t = binning.table
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(len(t)), t["bad_rate"] * 100, color=BLUE, width=0.7)
    ax.set_xticks(range(len(t)), t.index, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Default rate (%)")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    _save(fig, "02_monotonic_binning_loan_to_income.png")


def roc_chart(y, models: dict):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for (name, p), c in zip(models.items(), [BLUE, ORANGE]):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=name)
    ax.plot([0, 1], [0, 1], color=GREY_TEXT, lw=1, ls="--", label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve - hold-out test set")
    ax.legend(loc="lower right")
    _save(fig, "03_roc_curve.png")


def calibration_chart(cal):
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(cal))
    ax.bar(x - 0.18, cal["predicted_pd"] * 100, width=0.36, color=BLUE, label="Predicted PD")
    ax.bar(x + 0.18, cal["actual_dr"] * 100, width=0.36, color=ORANGE, label="Actual default rate")
    ax.set_xticks(x, [f"D{i}" for i in cal.index])
    ax.set_xlabel("PD decile (D1 = lowest risk)")
    ax.set_ylabel("%")
    ax.set_title("Calibration: predicted vs actual default rate")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "04_calibration.png")


def shap_chart(sv, Xs):
    imp = np.abs(sv).mean(0)
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(np.array(Xs.columns)[order], imp[order], color=ORANGE, height=0.6)
    ax.set_title("LightGBM challenger - mean |SHAP| (log-odds)")
    ax.set_xlabel("Mean absolute SHAP value")
    ax.grid(axis="y", visible=False)
    _save(fig, "05_shap_importance.png")


def grade_chart(gs):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(gs))
    ax.bar(x - 0.18, gs["predicted_pd_%"], width=0.36, color=BLUE, label="Predicted lifetime PD")
    ax.bar(x + 0.18, gs["actual_default_%"], width=0.36, color=ORANGE, label="Actual default rate")
    ax2_vals = gs["EL_rate_%"]
    for i, v in enumerate(ax2_vals):
        ax.text(i, max(gs["predicted_pd_%"].iloc[i], gs["actual_default_%"].iloc[i]) + 0.8,
                f"EL {v:.1f}%", ha="center", fontsize=8, color=GREY_TEXT)
    ax.set_xticks(x, gs.index.astype(str))
    ax.set_ylabel("%")
    ax.set_title("Risk grades: PD backtest and expected-loss rate")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "06_risk_grades.png")


def stress_chart(st):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    colors = [BLUE, YELLOW, ORANGE, RED]
    ax.bar(range(len(st)), st["lifetime_loss_$m"], color=colors, width=0.6)
    for i, (v, r) in enumerate(zip(st["lifetime_loss_$m"], st["lifetime_loss_rate_%"])):
        ax.text(i, v + 1.5, f"\\${v:.0f}M\n({r:.1f}%)", ha="center", fontsize=9)
    ax.set_xticks(range(len(st)), st.index, fontsize=9)
    ax.set_ylabel("Lifetime credit loss ($M)")
    ax.set_ylim(0, st["lifetime_loss_$m"].max() * 1.25)
    ax.set_title("Stress test: lifetime losses by macro scenario")
    ax.grid(axis="x", visible=False)
    _save(fig, "07_stress_test.png")


def loss_distribution_chart(losses, s):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(losses / 1e6, bins=120, color=BLUE, alpha=0.85)
    for label, key, c in [("Expected loss", "Expected loss", INK), ("VaR 99%", "VaR 99%", ORANGE),
                          ("VaR 99.9%", "VaR 99.9%", RED)]:
        ax.axvline(s[key], color=c, lw=1.5, ls="--")
        ax.text(s[key], ax.get_ylim()[1] * 0.92, f" {label}\n \\${s[key]:.1f}M", fontsize=8, color=c)
    ax.set_xlabel("12-month portfolio credit loss ($M)")
    ax.set_ylabel("Simulations")
    ax.set_title(f"Monte Carlo loss distribution ({config.N_SIMULATIONS:,} scenarios)")
    ax.grid(axis="x", visible=False)
    _save(fig, "08_loss_distribution.png")


def cutoff_chart(co):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(co["decline_rate_%"], co["realised_profit_$m"], color=BLUE, lw=2, label="Realised profit (backtest)")
    ax.plot(co["decline_rate_%"], co["exp_profit_$m"], color=AQUA, lw=2, ls="--", label="Model-expected profit")
    ax.plot(co["decline_rate_%"], co["risk_adj_profit_$m"], color=ORANGE, lw=2, label="Risk-adjusted profit (after capital charge)")
    ax.set_xlabel("Applicants declined, riskiest first (%)")
    ax.set_ylabel("Lifetime profit ($M)")
    ax.set_title("Score cut-off analysis")
    ax.legend(loc="upper right", fontsize=8)
    _save(fig, "09_cutoff_analysis.png")


def strategy_chart(sc):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = [n.split(":")[0].split("(")[0].strip() for n in sc.index]
    y = np.arange(len(sc))
    ax.barh(y, sc["realised_ROC_%"], color=[BLUE, AQUA, ORANGE], height=0.55)
    for i, (r, v, p) in enumerate(zip(sc["realised_ROC_%"], sc["volume_$m"], sc["realised_profit_$m"])):
        ax.text(r + 0.4, i, f"{r:.1f}%   (\\${p:.1f}M profit on \\${v:.0f}M volume)", va="center", fontsize=8)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, sc["realised_ROC_%"].max() * 1.8)
    ax.set_xlabel("Realised after-tax return on regulatory capital (%)")
    ax.set_title("Decision strategy comparison (backtest on hold-out loans)")
    ax.grid(axis="y", visible=False)
    _save(fig, "10_strategy_comparison.png")


def fed_scenario_chart(h, proj, bt):
    """Two panels: unemployment paths and charge-off paths (history + Fed 2026 scenarios)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    hist = h[h["quarter"] >= "2005Q1"]
    xh = np.arange(len(hist))
    xp = np.arange(len(hist), len(hist) + len(proj))
    ticks = [i for i, q in enumerate(list(hist["quarter"]) + list(proj["quarter"])) if q.endswith("Q1") and int(q[:4]) % 4 == 1]
    labels = [(list(hist["quarter"]) + list(proj["quarter"]))[i][:4] for i in ticks]
    for ax, hcol, cols, ttl, yl in [
        (axes[0], "unemployment_rate", [("u_baseline", "Fed baseline", BLUE), ("u_severe", "Fed severely adverse", RED)],
         "Unemployment rate: history and Fed 2026 scenarios", "%"),
        (axes[1], "consumer_chargeoff_rate", [("co_baseline_%", "Baseline projection", BLUE), ("co_severe_%", "Severely adverse projection", RED)],
         "Consumer-loan charge-off rate: history and projection", "% (annualised)")]:
        ax.plot(xh, hist[hcol], color=GREY_TEXT, lw=2, label="History")
        for c, lab, col in cols:
            ax.plot(np.r_[xh[-1], xp], np.r_[hist[hcol].iloc[-1], proj[c]], color=col, lw=2, label=lab)
        ax.axvspan(xh[-1], xp[-1], color="#f2f2f2", zorder=0)
        ax.set_xticks(ticks, labels)
        ax.set_title(ttl, fontsize=11)
        ax.set_ylabel(yl)
        ax.legend(loc="upper left", fontsize=8)
    # GFC backtest markers on the charge-off panel
    idx = [list(hist["quarter"]).index(q) for q in bt["quarter"]]
    axes[1].plot(idx, bt["model_%"], color=ORANGE, lw=1.5, ls="--", label="Model backtest 2008-10 (pre-overlay)")
    axes[1].legend(loc="upper left", fontsize=8)
    _save(fig, "11_fed_scenarios.png")


def fed_loss_chart(q, t):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(q))
    ax.bar(x - 0.18, q["Fed baseline"], width=0.36, color=BLUE, label="Fed baseline")
    ax.bar(x + 0.18, q["Fed severely adverse"], width=0.36, color=RED, label="Fed severely adverse")
    ax.set_xticks(x, q.index, fontsize=8)
    ax.set_ylabel("Quarterly credit loss ($M)")
    b, s = t["9q_loss_$m"]
    ax.set_title(f"9-quarter credit losses: \\${b:.0f}M baseline vs \\${s:.0f}M severely adverse")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    _save(fig, "12_fed_quarterly_losses.png")

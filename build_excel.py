"""Build reports/Credit_Risk_Model.xlsx - a live-formula Excel version of the risk engine.

Model outputs (PDs, exposures) are pasted as values; every downstream number
(EL, Basel correlation, capital K, RWA, stressed PD, stressed loss) is an Excel
formula driven by the Assumptions sheet, so a reviewer can change LGD or the
scenario severity and watch the whole workbook re-price.
"""
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from creditrisk import config
from run_pipeline import run

NAVY, BLUE_IN, GREY = "1F3864", "0000FF", "F2F2F2"
HDR = PatternFill("solid", fgColor=NAVY)
INPUT = PatternFill("solid", fgColor="FFF2CC")
TOTAL = PatternFill("solid", fgColor=GREY)
THIN = Border(bottom=Side(style="thin", color="BFBFBF"))


def header(ws, row, labels, col=1):
    for i, h in enumerate(labels):
        c = ws.cell(row=row, column=col + i, value=h)
        c.font, c.fill = Font(bold=True, color="FFFFFF"), HDR
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 32


def title(ws, text, sub):
    ws["A1"] = text
    ws["A1"].font = Font(bold=True, size=14, color=NAVY)
    ws["A2"] = sub
    ws["A2"].font = Font(italic=True, color="666666")


def widths(ws, w):
    for i, x in enumerate(w, 1):
        ws.column_dimensions[get_column_letter(i)].width = x


def df_to_sheet(ws, df, start_row, fmt=None, index=True):
    d = df.reset_index() if index else df
    header(ws, start_row, [str(c) for c in d.columns])
    for r, row in enumerate(d.itertuples(index=False), start_row + 1):
        for c, v in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=v.item() if hasattr(v, "item") else (str(v) if not isinstance(v, (int, float)) else v))
            if isinstance(v, float):
                cell.number_format = fmt or "#,##0.00"
            cell.border = THIN


def main():
    res = run(verbose=False)
    port, grades = res["port"], res["grades"]
    wb = Workbook()

    # ---------------------------------------------------------------- Assumptions
    ws = wb.active
    ws.title = "Assumptions"
    title(ws, "Credit Risk Model - Assumptions", "Yellow cells are inputs; every other sheet recalculates from them.")
    rows = [("LGD - base", config.LGD_BASE, "0.0%"), ("LGD - downturn (Basel & stress)", config.LGD_DOWNTURN, "0.0%"),
            ("Basel confidence level", config.CONFIDENCE, "0.0%"), ("Hurdle rate (cost of equity)", config.HURDLE_RATE, "0.0%"),
            ("Tax rate", config.TAX_RATE, "0.0%")]
    header(ws, 4, ["Assumption", "Value"])
    for i, (k, v, f) in enumerate(rows, 5):
        ws.cell(row=i, column=1, value=k)
        c = ws.cell(row=i, column=2, value=v)
        c.fill, c.number_format, c.font = INPUT, f, Font(color=BLUE_IN)
    ws["A11"] = "Stress scenarios (percentile of systematic factor)"
    ws["A11"].font = Font(bold=True)
    header(ws, 12, ["Scenario", "Percentile"])
    for i, (k, v) in enumerate(config.SCENARIOS.items(), 13):
        ws.cell(row=i, column=1, value=k)
        c = ws.cell(row=i, column=2, value=v)
        c.fill, c.number_format, c.font = INPUT, "0.0%", Font(color=BLUE_IN)
    widths(ws, [46, 14])

    # ---------------------------------------------------------------- Risk grades
    g = port.groupby("risk_grade", observed=True).agg(
        loans=("loan_amnt", "size"), exposure=("loan_amnt", "sum"), ead=("ead", "sum"),
        pd_life=("pd_lifetime", "mean"), pd12=("pd_12m", "mean"), actual=("bad_loan", "mean"),
        rate=("int_rate", "mean")).sort_index(ascending=False)
    ws = wb.create_sheet("Risk_Grades")
    title(ws, "Expected Loss & Basel IRB Capital by Risk Grade",
          "Columns B-H are model outputs (values); I-P are live Excel formulas.")
    cols = ["Risk grade", "Loans", "Exposure ($)", "EAD ($)", "Avg rate %", "Lifetime PD", "12m PD",
            "Actual default rate", "Lifetime EL ($)", "EL rate", "Basel correlation R",
            "Capital K (per $)", "Capital ($)", "RWA ($)", "RWA density", "PD backtest gap"]
    header(ws, 4, cols)
    r0 = 5
    for i, (grade, row) in enumerate(g.iterrows()):
        r = r0 + i
        vals = [str(grade), int(row.loans), float(row.exposure), float(row.ead), float(row.rate),
                float(row.pd_life), float(row.pd12), float(row.actual)]
        for c, v in enumerate(vals, 1):
            ws.cell(row=r, column=c, value=v)
        ws[f"I{r}"] = f"=F{r}*Assumptions!$B$5*D{r}"
        ws[f"J{r}"] = f"=I{r}/C{r}"
        ws[f"K{r}"] = (f"=0.03*(1-EXP(-35*G{r}))/(1-EXP(-35))"
                       f"+0.16*(1-(1-EXP(-35*G{r}))/(1-EXP(-35)))")
        ws[f"L{r}"] = (f"=Assumptions!$B$6*(_xlfn.NORM.S.DIST((_xlfn.NORM.S.INV(G{r})+SQRT(K{r})"
                       f"*_xlfn.NORM.S.INV(Assumptions!$B$7))/SQRT(1-K{r}),TRUE)-G{r})")
        ws[f"M{r}"] = f"=L{r}*C{r}"
        ws[f"N{r}"] = f"=M{r}*12.5"
        ws[f"O{r}"] = f"=N{r}/C{r}"
        ws[f"P{r}"] = f"=F{r}-H{r}"
    rt = r0 + len(g)
    ws[f"A{rt}"] = "Total / weighted"
    for col in "BCDIMN":
        ws[f"{col}{rt}"] = f"=SUM({col}{r0}:{col}{rt - 1})"
    for col in "EFGH":
        ws[f"{col}{rt}"] = f"=SUMPRODUCT({col}{r0}:{col}{rt - 1},$C{r0}:$C{rt - 1})/$C{rt}"
    ws[f"J{rt}"] = f"=I{rt}/C{rt}"
    ws[f"O{rt}"] = f"=N{rt}/C{rt}"
    ws[f"P{rt}"] = f"=F{rt}-H{rt}"
    for c in range(1, 17):
        ws.cell(row=rt, column=c).fill = TOTAL
        ws.cell(row=rt, column=c).font = Font(bold=True)
    for r in range(r0, rt + 1):
        for col, f in zip("BCDEFGHIJKLMNOP", ["#,##0", "$#,##0", "$#,##0", "0.00", "0.0%", "0.0%", "0.0%", "$#,##0",
                                               "0.0%", "0.000", "0.0%", "$#,##0", "$#,##0", "0.0%", "+0.0%;-0.0%"]):
            ws[f"{col}{r}"].number_format = f
    ws[f"A{rt + 2}"] = ("Note: capital here applies the Basel formula to each grade's average PD; the Python "
                        "engine applies it loan-by-loan, so totals differ slightly (Jensen's inequality).")
    ws[f"A{rt + 2}"].font = Font(italic=True, color="666666")
    widths(ws, [16, 9, 15, 15, 10, 11, 9, 12, 15, 9, 12, 12, 14, 15, 11, 12])
    ws.freeze_panes = "B5"

    # ---------------------------------------------------------------- Stress test
    ws = wb.create_sheet("Stress_Test")
    title(ws, "Macro Stress Test - Vasicek Conditional PD",
          "Stressed PD = N( (N^-1(PD) + sqrt(R) * N^-1(q)) / sqrt(1-R) ); baseline uses through-the-cycle PD and base LGD.")
    scen = list(config.SCENARIOS)
    header(ws, 4, ["Risk grade"] + [f"{s}\n12m PD" for s in scen] + [f"{s}\n12m loss ($)" for s in scen])
    n = len(scen)
    for i in range(len(g)):
        r, gr = 5 + i, 5 + i  # same row layout as Risk_Grades
        ws[f"A{r}"] = f"=Risk_Grades!A{gr}"
        for j in range(n):
            pc = get_column_letter(2 + j)
            lc = get_column_letter(2 + n + j)
            q = f"Assumptions!$B${13 + j}"
            if j == 0:
                ws[f"{pc}{r}"] = f"=Risk_Grades!G{gr}"
                ws[f"{lc}{r}"] = f"={pc}{r}*Assumptions!$B$5*Risk_Grades!D{gr}"
            else:
                ws[f"{pc}{r}"] = (f"=_xlfn.NORM.S.DIST((_xlfn.NORM.S.INV(Risk_Grades!G{gr})+SQRT(Risk_Grades!K{gr})"
                                  f"*_xlfn.NORM.S.INV({q}))/SQRT(1-Risk_Grades!K{gr}),TRUE)")
                ws[f"{lc}{r}"] = f"={pc}{r}*Assumptions!$B$6*Risk_Grades!D{gr}"
            ws[f"{pc}{r}"].number_format = "0.0%"
            ws[f"{lc}{r}"].number_format = "$#,##0"
    rt = 5 + len(g)
    ws[f"A{rt}"] = "Portfolio"
    for j in range(n):
        lc = get_column_letter(2 + n + j)
        ws[f"{lc}{rt}"] = f"=SUM({lc}5:{lc}{rt - 1})"
        ws[f"{lc}{rt}"].number_format = "$#,##0"
        ws[f"{lc}{rt}"].font = Font(bold=True)
    ws[f"A{rt + 2}"] = "Unexpected loss vs baseline ($)"
    ws[f"A{rt + 3}"] = "Basel capital coverage (x)"
    base = get_column_letter(2 + n)
    for j in range(1, n):
        lc = get_column_letter(2 + n + j)
        ws[f"{lc}{rt + 2}"] = f"={lc}{rt}-{base}{rt}"
        ws[f"{lc}{rt + 2}"].number_format = "$#,##0"
        ws[f"{lc}{rt + 3}"] = f"=Risk_Grades!M{5 + len(g)}/{lc}{rt + 2}"
        ws[f"{lc}{rt + 3}"].number_format = "0.00\"x\""
    widths(ws, [30] + [14] * (2 * n))

    # ---------------------------------------------------------------- Output tables
    for name, key, fmt in [("Model_Performance", "metrics", "0.000"), ("Strategy", "strategies", "#,##0.00"),
                           ("Breakeven_Pricing", "pricing", "#,##0.00"), ("Cutoff_Analysis", "cutoffs", "#,##0.00"),
                           ("Scorecard_Points", None, "0.000")]:
        ws = wb.create_sheet(name)
        if key:
            df_to_sheet(ws, res[key], 3, fmt, index=key != "cutoffs")
        else:
            df_to_sheet(ws, res["sc"].points_table(), 3, fmt, index=False)
        ws["A1"] = name.replace("_", " ")
        ws["A1"].font = Font(bold=True, size=14, color=NAVY)
        for i in range(1, 15):
            ws.column_dimensions[get_column_letter(i)].width = 18
        ws.column_dimensions["A"].width = 46 if name == "Strategy" else 24

    out = config.ROOT / "reports" / "Credit_Risk_Model.xlsx"
    wb.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()

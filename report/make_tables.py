"""Build every LaTeX results table of the report from the project's result files.

Run from the project root (after run_all.sh, or any time results change):
    python report/make_tables.py
Writes report/tables/*.tex; main.tex includes them with \\input. Numbers are never typed by
hand: rerunning this after a rerun of the experiments updates every table.
Every regression number is mean +/- std over 3 seeds; nRMSE = RMSE / capacity.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path("results")
OUT = Path("report/tables")
OUT.mkdir(parents=True, exist_ok=True)
R = pd.read_csv(RES / "results.csv")

CITY = {"davis": "Davis", "huron": "Huron", "snt_barb": "Santa Barbara",
        "lajolla": "La Jolla", "amhst": "Amherst"}
SAME = {"Davis": "davis_5hr_daily_11_16", "Huron": "huron_5hr_daily_11_16",
        "Santa Barbara": "snt_barb_5hr_daily_11_16", "La Jolla": "lajolla_5hr_daily_11_16",
        "Amherst": "amhst_5hr_daily_18_20_aligned"}
METHOD = {"persistence_lag1": "Persistence", "persistence": "Persistence",
          "linear_ghi": "Linear on GHI", "ridge": "Ridge", "random_forest": "Random forest",
          "lightgbm": "LightGBM", "mlp": "MLP", "lstm": "LSTM", "logreg": "Logistic regression",
          "majority": "Majority class"}


def signed(x, fmt):
    """Signed number with a real minus sign in LaTeX, e.g. +0.0303 / $-$0.0123."""
    return f"{x:{fmt}}".replace("-", "$-$")


def pm(mean, std, digits=4, bold=False):
    s = f"{mean:.{digits}f}\\,$\\pm$\\,{std:.{digits}f}"
    return f"\\textbf{{{s}}}" if bold else s


def get(problem, setup, method, fs, train_on, test_on=None, metric="nrmse"):
    q = R[(R.problem == problem) & (R.setup == setup) & (R.method == method) &
          (R.feature_set == fs) & (R.train_on == train_on) & (R.test_on == (test_on or train_on))]
    if len(q) != 1:
        raise KeyError(f"{problem}/{setup}/{method}/{fs}/{train_on}->{test_on}: {len(q)} rows")
    return float(q[f"{metric}_mean"].iloc[0]), float(q[f"{metric}_std"].iloc[0])


def capacity(slug):
    """Capacity (kW) recovered from any logged run: RMSE_kW / nRMSE."""
    q = R[(R.problem == "P2") & (R.setup.isin(["same_city", "history_3yr"])) &
          (R.train_on == slug) & (R.method == "ridge")].iloc[0]
    return q.rmse_kw_mean / q.nrmse_mean


def table(name, colspec, header, rows, caption, label, resize=True, notes=None):
    body = "\n".join(rows)
    tab = (f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
           f"{body}\n\\bottomrule\n\\end{{tabular}}")
    if resize:
        # shrink only if wider than the text; never enlarge a narrow table
        tab = f"\\resizebox{{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}}{{!}}{{%\n{tab}}}"
    note = f"\n\\par\\smallskip{{\\footnotesize {notes}}}" if notes else ""
    tex = (f"\\begin{{table}}[!htbp]\n\\centering\\small\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
           f"{tab}{note}\n\\end{{table}}\n")
    (OUT / f"{name}.tex").write_text(tex)
    print(f"wrote {OUT / name}.tex")


def bold_min(values):
    best = min(v[0] for v in values)
    return [pm(m, s, bold=(m == best)) for m, s in values]


# Data: the nine sheets
def t_data():
    s = pd.read_csv("data/processed/sheet_summary.csv")
    rows = []
    for r in s.sort_values(["years", "file"], ascending=[True, True]).itertuples():
        city = CITY[r.file.split("_5hr")[0]]
        cap = f"{capacity(r.file):.1f}"
        rows.append(f"{city} & {r.years} & {r.rows:,} & {cap} \\\\")
    table("tab_data", "llrr", "City & Years & Rows & Capacity (kW)", rows,
          "The nine sheets, each with 22 columns. Capacity is the highest power in each "
          "sheet's training period.",
          "tab:data", resize=False)


# Data: Amherst raw vs aligned
def t_amherst():
    a = pd.read_csv(RES / "p2_amherst_raw_vs_aligned.csv")
    names = {"random_forest_regression_lags": "Random forest + lags",
             "lightgbm_regression_lags": "LightGBM + lags", "ridge_regression_lags": "Ridge + lags",
             "random_forest_regression": "Random forest", "lightgbm_regression": "LightGBM",
             "ridge_regression": "Ridge", "linear_ghi_ghi_only": "Linear on GHI",
             "mlp_regression_lags": "MLP + lags", "mlp_regression": "MLP",
             "persistence_lag1_none": "Persistence (control)"}
    rows = [f"{names.get(r.model, r.model)} & {r.nrmse_raw:.4f} & {r.nrmse_aligned:.4f} & "
            f"{signed(100 * r.improvement, '+.0f')}\\% \\\\" for r in a.itertuples()]
    table("tab_amherst", "lrrr", "Model & Raw & Aligned & Improvement", rows,
          f"Amherst test nRMSE before and after the daylight-saving alignment, scored on the "
          f"same {int(a.n_rows.iloc[0]):,} test rows (seed 0). nRMSE is the RMSE divided by "
          "capacity (Section~\\ref{sec:methods}).", "tab:amherst", resize=False)


# P1
def t_p1():
    cols = [("sky", "sky", "davis_5hr_daily_11_16"), ("sky", "sky_no_cloud", "davis_5hr_daily_11_16"),
            ("sky", "sky", "amhst_5hr_daily_18_20"), ("sky", "sky_no_cloud", "amhst_5hr_daily_18_20"),
            ("regime", "regression", "davis_5hr_daily_11_16"),
            ("regime", "regression", "amhst_5hr_daily_18_20_aligned")]
    methods = ["majority", "logreg", "random_forest", "lightgbm", "mlp"]
    vals = {m: [get("P1", t, m, fs, sl, metric="balanced_acc") for t, fs, sl in cols] for m in methods}
    best = [max(vals[m][j][0] for m in methods) for j in range(len(cols))]
    rows = [f"{METHOD[m]} & " + " & ".join(
        pm(v[0], v[1], 3, bold=(v[0] == best[j])) for j, v in enumerate(vals[m])) + " \\\\"
        for m in methods]
    # Second block: macro-F1 (also penalizes false alarms; see Section 3)
    f1 = {m: [get("P1", t, m, fs, sl, metric="macro_f1") for t, fs, sl in cols] for m in methods}
    best_f1 = [max(f1[m][j][0] for m in methods) for j in range(len(cols))]
    rows.append(f"\\midrule\n\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{Macro-F1}}}} \\\\")
    rows += [f"{METHOD[m]} & " + " & ".join(
        pm(v[0], v[1], 3, bold=(v[0] == best_f1[j])) for j, v in enumerate(f1[m])) + " \\\\"
        for m in methods]
    rows.insert(0, f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{Balanced accuracy}}}} \\\\")
    header = ("& \\multicolumn{4}{c}{Sky condition} & \\multicolumn{2}{c}{Generation regime} \\\\\n"
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
              "Method & Davis & Davis, no Cloud Type & Amherst & Amherst, no Cloud Type & Davis & Amherst")
    table("tab_p1", "lcccccc", header, rows,
          "P1 balanced accuracy and macro-F1 on the test period. Always predicting the "
          "majority class gives a balanced accuracy of 0.333. The best score in each column "
          "is in bold.", "tab:p1")


# P2 same-city
def t_p2_same():
    cities = list(SAME)
    rows = []
    blocks = [("With lags (\\texttt{regression\\_lags})",
               [("persistence_lag1", "none"), ("linear_ghi", "ghi_only"), ("ridge", "regression_lags"),
                ("random_forest", "regression_lags"), ("lightgbm", "regression_lags"),
                ("mlp", "regression_lags")]),
              ("Without lags (\\texttt{regression})",
               [("ridge", "regression"), ("random_forest", "regression"),
                ("lightgbm", "regression"), ("mlp", "regression")])]
    for title, ms in blocks:
        rows.append(f"\\multicolumn{{{len(cities) + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\")
        vals = {m: [get("P2", "same_city", m, fs, SAME[c]) for c in cities] for m, fs in ms}
        best = [min(vals[m][j][0] for m, _ in ms) for j in range(len(cities))]
        for m, fs in ms:
            rows.append(f"{METHOD[m]} & " + " & ".join(
                pm(*v, bold=(v[0] == best[j])) for j, v in enumerate(vals[m])) + " \\\\")
        best_kw = []
        for j, c in enumerate(cities):
            m_best = [m for m, _ in ms if vals[m][j][0] == best[j]][0]
            best_kw.append(get("P2", "same_city", m_best, dict(ms)[m_best], SAME[c], metric="rmse_kw"))
        rows.append("RMSE of the best (kW) & " + " & ".join(
            f"{m:.2f}\\,$\\pm$\\,{s:.2f}" for m, s in best_kw) + " \\\\")
        best_mae = [get("P2", "same_city", [m for m, _ in ms if vals[m][j][0] == best[j]][0],
                        dict(ms)[[m for m, _ in ms if vals[m][j][0] == best[j]][0]], SAME[c],
                        metric="mae_kw") for j, c in enumerate(cities)]
        rows.append("MAE of the best (kW) & " + " & ".join(
            f"{m:.2f}\\,$\\pm$\\,{s:.2f}" for m, s in best_mae) + " \\\\")
        rows.append("\\midrule")
    rows.pop()
    table("tab_p2_same", "l" + "c" * len(cities), "Method & " + " & ".join(cities), rows,
          "P2 same-city nowcasting test nRMSE, with RMSE and MAE in kW for the best model. "
          "Amherst uses the timestamp-aligned sheet. "
          "The best result for each city is in bold.", "tab:p2same")


# P2 cross-city
def t_p2_cross():
    src = "davis_5hr_daily_11_16"
    rows = []
    for c in ["Amherst", "La Jolla", "Huron", "Santa Barbara"]:
        tgt = SAME[c]
        zs = {m: get("P2", "cross_city_clipped", m, "regression_lags", src, tgt)
              for m in ["ridge", "random_forest", "lightgbm", "mlp"]}
        sc = {m: get("P2", "same_city", m, "regression_lags", tgt)
              for m in ["ridge", "random_forest", "lightgbm", "mlp"]}
        bz = min(zs, key=lambda m: zs[m][0])
        bs = min(sc, key=lambda m: sc[m][0])
        lin = get("P2", "cross_city_clipped", "linear_ghi", "ghi_only", src, tgt)[0] / \
            get("P2", "same_city", "linear_ghi", "ghi_only", tgt)[0]
        rows.append(f"{c} & {pm(*zs[bz])} ({METHOD[bz]}) & {pm(*sc[bs])} ({METHOD[bs]}) & "
                    f"{zs[bz][0] / sc[bs][0]:.2f} & {lin:.2f} \\\\")
    table("tab_p2_cross", "lllcc",
          "Target & Best zero-shot from Davis & Best same-city & Ratio & Linear-on-GHI ratio", rows,
          "P2 cross-city transfer from Davis (with lags, inputs clipped to the Davis training "
          "range). The ratio is the zero-shot nRMSE divided by the target's own best nRMSE.",
          "tab:p2cross")


# P2 forecasting
def t_p2_forecast():
    ms = [m for m in ["persistence", "ridge", "lightgbm", "lstm", "gru"]
          if ((R.setup == "forecast") & (R.method == m)).any()]
    names = {**METHOD, "gru": "GRU"}
    rows = []
    for c in ["Davis", "Amherst"]:
        slug = SAME[c]
        per = get("P2", "forecast", "persistence", "window12", slug)[0]
        vals = {m: get("P2", "forecast", m, "window12", slug) for m in ms}
        best = min(v[0] for v in vals.values())
        cells = []
        for m in ms:
            skill = "" if m == "persistence" else f" ({100 * (1 - vals[m][0] / per):.0f}\\%)"
            cells.append(pm(*vals[m], bold=(vals[m][0] == best)) + skill)
        rows.append(f"{c} & " + " & ".join(cells) + " \\\\")
    table("tab_p2_forecast", "l" + "c" * len(ms), "City & " + " & ".join(names[m] for m in ms), rows,
          "P2 forecasting test nRMSE, predicting the next step from the last 12 steps. "
          "The skill in brackets is 1 $-$ (model nRMSE / persistence nRMSE). The best result "
          "for each city is in bold.", "tab:p2forecast")


# P2 3-year vs 6-year
def t_p2_history():
    h = pd.read_csv(RES / "p2_history_ablation.csv")
    rows = []
    for city in ["davis", "huron", "lajolla", "snt_barb"]:
        for m in ["ridge", "random_forest", "lightgbm"]:
            r = h[(h.city == city) & (h.method == m)].iloc[0]
            rows.append(f"{CITY[city] if m == 'ridge' else ''} & {METHOD[m]} & "
                        f"{pm(r.nrmse_3yr, r.std_3yr)} & {pm(r.nrmse_6yr, r.std_6yr)} & "
                        f"{signed(r.change_pct, '+.1f')}\\% \\\\")
        rows.append("\\addlinespace")
    rows.pop()
    table("tab_p2_history", "llccr",
          "City & Method & 3 years (2014--16) & 6 years (2011--16) & Change", rows,
          "Test nRMSE with 3 and 6 years of history (with lags), on the same test rows "
          "(May 27 to December 31, 2016), which differ from those in Table~\\ref{tab:p2same}. "
          "A negative change means more history helps.", "tab:p2history", resize=False)


# P3
def t_p3():
    p = pd.read_csv(RES / "p3_davis_5hr_daily_11_16_summary.csv")
    name = {"raw": "Raw (no compression)", "pca": "PCA", "kpca": "Kernel PCA (RBF)", "ae": "Autoencoder"}
    rows = []
    for red in ["raw", "pca", "kpca", "ae"]:
        ds = [None] if red == "raw" else sorted(p[p.reducer == red].d.unique())
        for d in ds:
            pick = (p.reducer == red) if red == "raw" else (p.reducer == red) & (p.d == d)
            s = p[pick & (p.task == "sky")].iloc[0]
            w = p[pick & (p.task == "power")].iloc[0]
            dd = "25 / 33" if red == "raw" else str(d)
            rec = "--" if red == "raw" else f"{s.recon_mse_mean:.2f} / {w.recon_mse_mean:.2f}"
            rows.append(f"{name[red] if (red == 'raw' or d == 2) else ''} & {dd} & "
                        f"{pm(s.balanced_acc_mean, s.balanced_acc_std, 3)} & "
                        f"{pm(w.nrmse_mean, w.nrmse_std)} & {rec} \\\\")
        rows.append("\\addlinespace")
    rows.pop()
    table("tab_p3", "llccc",
          "Reducer & $d$ & Sky: balanced acc.\\ ($\\uparrow$) & Power: nRMSE ($\\downarrow$) & "
          "Reconstruction MSE, sky / power", rows,
          "P3 at Davis. A fixed downstream model (random forest for sky, LightGBM for power) "
          "is trained on the compressed inputs. Reconstruction MSE is measured on the "
          "standardized test inputs.", "tab:p3")


# P4
def t_p4():
    p = pd.read_csv(RES / "p4_davis_5hr_daily_11_16_summary.csv")
    ms = ["rf", "rf_self_train", "mlp", "mlp_pretrain", "lightgbm"]
    rows = []
    for f in sorted(p.fraction.unique()):
        g = p[p.fraction == f].set_index("method")
        best = g.loc[ms, "mean"].min()
        cells = [pm(g.loc[m, "mean"], g.loc[m, "std"], bold=(g.loc[m, "mean"] == best)) for m in ms]
        rows.append(f"{100 * f:g}\\% & {int(g['n_labeled'].iloc[0]):,} & " + " & ".join(cells) + " \\\\")
    # Spec's "AUC of the label-efficiency curve": mean nRMSE over 10-50% labels
    # (trapezoid rule on the fraction axis, divided by its width). Lower = better.
    span = p[(p.fraction >= 0.1) & (p.fraction <= 0.5)]
    auc = {m: np.trapezoid(g.sort_values("fraction")["mean"], g.sort_values("fraction").fraction) / 0.4
           for m, g in span.groupby("method")}
    best = min(auc[m] for m in ms)
    rows.append("\\midrule")
    rows.append("Curve summary, 10--50\\% & & " + " & ".join(
        f"\\textbf{{{auc[m]:.4f}}}" if auc[m] == best else f"{auc[m]:.4f}" for m in ms) + " \\\\")
    table("tab_p4", "lrccccc",
          "Labels & $n$ & Random forest & RF + self-training & MLP & MLP + pretraining & LightGBM",
          rows, "P4 at Davis (power, no lags): test nRMSE when only a fraction of the training "
          "rows keep their labels. The labeled rows change with the seed. The best result in each "
          "row is in bold. The curve summary (the area under the curve, AUC, in the project specification) is the mean nRMSE over "
          "10--50\\% labels by the trapezoid rule, so lower is better.",
          "tab:p4")


# P5
def t_p5():
    s = pd.read_csv(RES / "p5_summary.csv")
    g = pd.read_csv(RES / "p5_gain_table.csv").set_index("k")
    ms = ["target_linear_ghi", "target_ridge", "target_mlp", "transfer_recal", "transfer_finetune"]
    rows = []
    for k in [10, 50, 100, 1000]:
        q = s[s.k == k].set_index("method")
        best = q.loc[ms, "mean"].min()
        cells = [pm(q.loc[m, "mean"], q.loc[m, "std"], bold=(q.loc[m, "mean"] == best)) for m in ms]
        rows.append(f"{k:,} & " + " & ".join(cells) +
                    f" & {signed(g.loc[k, 'gain_vs_few_shot'], '+.4f')} & {signed(g.loc[k, 'gain_vs_zero_shot'], '+.4f')} \\\\")
    z = s[s.k == 0].set_index("method")
    ceil = s[s.method == "target_all_lgbm"].iloc[0]
    header = ("& \\multicolumn{3}{c}{Few-shot (target rows only)} & \\multicolumn{2}{c}{Transfer from Davis} "
              "& \\multicolumn{2}{c}{Gain of best transfer} \\\\\n"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\n"
              "$k$ & Linear on GHI & Ridge & MLP & Recalibration & Fine-tuning & vs few-shot & vs zero-shot")
    table("tab_p5", "rccccccc", header, rows,
          "P5 test nRMSE for transfer from Davis to Amherst with $k$ labeled Amherst rows. "
          f"With no Amherst labels (zero-shot), LightGBM scores "
          f"{pm(z.loc['zero_shot_lgbm', 'mean'], z.loc['zero_shot_lgbm', 'std'])} and the MLP "
          f"{pm(z.loc['zero_shot_mlp', 'mean'], z.loc['zero_shot_mlp', 'std'])}. LightGBM "
          f"trained on all {int(ceil.k):,} Amherst training rows scores "
          f"{pm(ceil['mean'], ceil['std'])}. The gain is the baseline nRMSE minus the transfer "
          "nRMSE, so a positive gain means transfer helped.", "tab:p5")


# Ablation summary (one row per ablation, from the logged runs)
def t_ablations():
    D, A, AR = SAME["Davis"], SAME["Amherst"], "amhst_5hr_daily_18_20"
    h = pd.read_csv(RES / "p2_history_ablation.csv").set_index(["city", "method"])
    a = pd.read_csv(RES / "p2_amherst_raw_vs_aligned.csv").set_index("model")
    p3 = pd.read_csv(RES / "p3_davis_5hr_daily_11_16_summary.csv")
    p4 = pd.read_csv(RES / "p4_davis_5hr_daily_11_16_summary.csv").set_index(["fraction", "method"])
    p5 = pd.read_csv(RES / "p5_summary.csv").set_index(["k", "method"])
    p3_best = p3[(p3.task == "power") & (p3.reducer != "raw")].nsmallest(1, "nrmse_mean").iloc[0]
    rows_ = [
        # (what is removed / changed, problem and model, metric, before, after, lower_is_better)
        ("Power lags (past output)", "P2 Davis, LightGBM", "nRMSE",
         get("P2", "same_city", "lightgbm", "regression", D)[0],
         get("P2", "same_city", "lightgbm", "regression_lags", D)[0], True, "without", "with"),
        ("Daylight-saving alignment", "P2 Amherst, LightGBM (no lags)", "nRMSE",
         a.loc["lightgbm_regression", "nrmse_raw"], a.loc["lightgbm_regression", "nrmse_aligned"],
         True, "raw", "aligned"),
        ("Input clipping (cross-city)", "P2 Davis$\\rightarrow$Amherst, MLP + lags", "nRMSE",
         get("P2", "cross_city", "mlp", "regression_lags", "davis_5hr_daily_11_16", A)[0],
         get("P2", "cross_city_clipped", "mlp", "regression_lags", "davis_5hr_daily_11_16", A)[0],
         True, "raw", "clipped"),
        ("Training history 3 $\\rightarrow$ 6 years", "P2 Davis, LightGBM + lags", "nRMSE",
         h.loc[("davis", "lightgbm"), "nrmse_3yr"], h.loc[("davis", "lightgbm"), "nrmse_6yr"],
         True, "3 yr", "6 yr"),
        ("Training history 3 $\\rightarrow$ 6 years", "P2 Santa Barbara, LightGBM + lags", "nRMSE",
         h.loc[("snt_barb", "lightgbm"), "nrmse_3yr"], h.loc[("snt_barb", "lightgbm"), "nrmse_6yr"],
         True, "3 yr", "6 yr"),
        ("Cloud Type input", "P1 Davis sky, random forest", "bal.\\ acc.",
         get("P1", "sky", "random_forest", "sky_no_cloud", D, metric="balanced_acc")[0],
         get("P1", "sky", "random_forest", "sky", D, metric="balanced_acc")[0], False, "without", "with"),
        (f"Compression (best: {p3_best.reducer.upper()}, $d$={p3_best.d})", "P3 Davis power, LightGBM",
         "nRMSE", p3[(p3.task == "power") & (p3.reducer == "raw")].nrmse_mean.iloc[0],
         p3_best.nrmse_mean, True, "raw", "compressed"),
        ("Unlabeled data (self-training)", "P4 Davis, 2\\% labels, RF", "nRMSE",
         p4.loc[(0.02, "rf"), "mean"], p4.loc[(0.02, "rf_self_train"), "mean"], True, "without", "with"),
        ("Fine-tuning on $k$ = 100 target rows", "P5 Davis$\\rightarrow$Amherst, MLP", "nRMSE",
         p5.loc[(0, "zero_shot_mlp"), "mean"], p5.loc[(100, "transfer_finetune"), "mean"],
         True, "zero-shot", "fine-tuned"),
    ]
    rows = []
    for what, where, metric, before, after, lower, lb, la in rows_:
        change = 100 * (after - before) / before
        better = (after < before) if lower else (after > before)
        rows.append(f"{what} & {where} & {metric} & {before:.4f} ({lb}) & {after:.4f} ({la}) & "
                    f"{signed(change, '+.0f')}\\%{'' if better else '$^{\\ast}$'} \\\\")
    table("tab_ablations", "lllccr",
          "Ablation & Problem, model & Metric & Before & After & Change", rows,
          "Summary of the ablations. Values are the mean of 3 seeds, except the Amherst "
          "alignment, which uses seed 0. An asterisk marks a change that made the result worse.",
          "tab:ablations")


# Comparison with Sauter et al. (2023), the paper this dataset comes from
# Their best same-city R^2 (6-year sheets: their Table 3; Amherst has 3 years only: their
# Table 1). Their inputs were the weather columns only (no past power), and their 70/30 split
# was RANDOM for all models except the LSTM/GRU (their Sec. 2.3). Their RMSE units are not
# stated, so only R^2 is compared. Values copied from the paper: check against its tables.
PAPER_R2 = {"Davis": ("Kernel ridge", 0.962847), "Huron": ("Kernel ridge", 0.948526),
            "Santa Barbara": ("Bagging / RF", 0.848578), "La Jolla": ("Ensemble bagging", 0.860190),
            "Amherst": ("Ensemble bagging", 0.818208)}


def t_paper():
    def best(slug, fs):
        q = R[(R.problem == "P2") & (R.setup == "same_city") & (R.train_on == slug) &
              (R.feature_set == fs)].nsmallest(1, "nrmse_mean").iloc[0]
        return f"{q.r2_mean:.3f} ({METHOD[q.method]})"
    rows = []
    for c, (pm_, pr2) in PAPER_R2.items():
        if c == "Amherst":
            raw = "amhst_5hr_daily_18_20"
            rows.append(f"Amherst, raw (3 yr) & {pr2:.3f} ({pm_}) & {best(raw, 'regression')} & "
                        f"{best(raw, 'regression_lags')} \\\\")
            rows.append(f"Amherst, aligned (3 yr) & -- & {best(SAME[c], 'regression')} & "
                        f"{best(SAME[c], 'regression_lags')} \\\\")
        else:
            rows.append(f"{c} (6 yr) & {pr2:.3f} ({pm_}) & {best(SAME[c], 'regression')} & "
                        f"{best(SAME[c], 'regression_lags')} \\\\")
    header = ("& Sauter et al.~\\cite{sauter} & \\multicolumn{2}{c}{This project} \\\\\n"
              "\\cmidrule(lr){3-4}\n"
              "Sheet & weather only, random split & weather only & + power lags")
    table("tab_paper", "llll", header, rows,
          "Best same-city test $R^2$ compared with Sauter et al. The test sets differ (a mostly "
          "random split there, a chronological split here), so the comparison is only indicative.",
          "tab:paper")


if __name__ == "__main__":
    for f in [t_data, t_amherst, t_p1, t_p2_same, t_p2_cross, t_p2_forecast, t_p2_history,
              t_p3, t_p4, t_p5, t_ablations, t_paper]:
        f()

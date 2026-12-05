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
        tab = f"\\resizebox{{\\linewidth}}{{!}}{{%\n{tab}}}"
    note = f"\n\\par\\smallskip{{\\footnotesize {notes}}}" if notes else ""
    tex = (f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
           f"{tab}{note}\n\\end{{table}}\n")
    (OUT / f"{name}.tex").write_text(tex)
    print(f"wrote {OUT / name}.tex")


def bold_min(values):
    best = min(v[0] for v in values)
    return [pm(m, s, bold=(m == best)) for m, s in values]


# ── Data: the nine sheets ───────────────────────────────────────────────
def t_data():
    s = pd.read_csv("data/processed/sheet_summary.csv")
    rows = []
    for r in s.sort_values(["years", "file"], ascending=[True, True]).itertuples():
        city = CITY[r.file.split("_5hr")[0]]
        cap = f"{capacity(r.file):.1f}"
        rows.append(f"{city} & {r.years} & {r.rows:,} & {cap} \\\\")
    table("tab_data", "llrr", "City & Years & Rows & Capacity (kW)", rows,
          "The nine sheets. 11 readings per day (10:00--15:00, every 30 min); 22 columns. "
          "Capacity = highest power in each sheet's training period.",
          "tab:data", resize=False)


# ── Data: Amherst raw vs aligned ────────────────────────────────────────
def t_amherst():
    a = pd.read_csv(RES / "p2_amherst_raw_vs_aligned.csv")
    names = {"random_forest_regression_lags": "Random forest + lags",
             "lightgbm_regression_lags": "LightGBM + lags", "ridge_regression_lags": "Ridge + lags",
             "random_forest_regression": "Random forest", "lightgbm_regression": "LightGBM",
             "ridge_regression": "Ridge", "linear_ghi_ghi_only": "Linear on GHI",
             "persistence_lag1_none": "Persistence (control)"}
    rows = [f"{names.get(r.model, r.model)} & {r.nrmse_raw:.4f} & {r.nrmse_aligned:.4f} & "
            f"{signed(100 * r.improvement, '+.0f')}\\% \\\\" for r in a.itertuples()]
    table("tab_amherst", "lrrr", "Model & Raw & Aligned & Improvement", rows,
          f"Amherst before and after the daylight-saving alignment, on the same "
          f"{int(a.n_rows.iloc[0]):,} test rows (nRMSE, seed 0).", "tab:amherst", resize=False)


# ── P1 ──────────────────────────────────────────────────────────────────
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
    header = ("& \\multicolumn{4}{c}{Sky condition} & \\multicolumn{2}{c}{Generation regime} \\\\\n"
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
              "Method & Davis & Davis, no Cloud Type & Amherst & Amherst, no Cloud Type & Davis & Amherst")
    table("tab_p1", "lcccccc", header, rows,
          "P1: balanced accuracy on the test period (mean $\\pm$ std, 3 seeds). "
          "Floor = 0.333. Best per column in bold.", "tab:p1")


# ── P2 same-city ────────────────────────────────────────────────────────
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
        rows.append("\\midrule")
    rows.pop()
    table("tab_p2_same", "l" + "c" * len(cities), "Method & " + " & ".join(cities), rows,
          "P2 same-city nowcasting: test nRMSE (mean $\\pm$ std, 3 seeds). "
          "Amherst = timestamp-aligned sheet. Best per city in bold.", "tab:p2same")


# ── P2 cross-city ───────────────────────────────────────────────────────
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
          "P2 cross-city: Davis models applied unchanged to each target's test period "
          "(inputs clipped to the Davis training range; with lags), against the target's own "
          "best model. Ratio = zero-shot / same-city nRMSE.", "tab:p2cross")


# ── P2 forecasting ──────────────────────────────────────────────────────
def t_p2_forecast():
    rows = []
    for c in ["Davis", "Amherst"]:
        slug = SAME[c]
        per = get("P2", "forecast", "persistence", "window12", slug)[0]
        cells = []
        for m in ["persistence", "ridge", "lightgbm", "lstm"]:
            v = get("P2", "forecast", m, "window12", slug)
            skill = "" if m == "persistence" else f" ({100 * (1 - v[0] / per):.0f}\\%)"
            cells.append(pm(*v) + skill)
        rows.append(f"{c} & " + " & ".join(cells) + " \\\\")
    table("tab_p2_forecast", "lcccc", "City & Persistence & Ridge & LightGBM & LSTM", rows,
          "P2 forecasting (last 12 steps $\\rightarrow$ next step): test nRMSE "
          "(mean $\\pm$ std, 3 seeds); in brackets, skill = 1 $-$ nRMSE / persistence.",
          "tab:p2forecast")


# ── P2 3-year vs 6-year ─────────────────────────────────────────────────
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
          "3-year vs 6-year history: same end date (May 26, 2016) and the same test rows "
          "(May 27 -- Dec 31, 2016); only the training start differs. Test nRMSE (mean $\\pm$ "
          "std, 3 seeds), with lags. Negative change = more history helped. These test rows "
          "differ from Table~\\ref{tab:p2same}.", "tab:p2history", resize=False)


# ── P3 ──────────────────────────────────────────────────────────────────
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
          "P3 on Davis: a fixed downstream model (random forest for sky, LightGBM for power) "
          "on compressed inputs. Mean $\\pm$ std, 3 seeds. Reconstruction MSE on test inputs "
          "(standardized units).", "tab:p3")


# ── P4 ──────────────────────────────────────────────────────────────────
def t_p4():
    p = pd.read_csv(RES / "p4_davis_5hr_daily_11_16_summary.csv")
    ms = ["rf", "rf_self_train", "mlp", "mlp_pretrain", "lightgbm"]
    rows = []
    for f in sorted(p.fraction.unique()):
        g = p[p.fraction == f].set_index("method")
        best = g.loc[ms, "mean"].min()
        cells = [pm(g.loc[m, "mean"], g.loc[m, "std"], bold=(g.loc[m, "mean"] == best)) for m in ms]
        rows.append(f"{100 * f:g}\\% & {int(g['n_labeled'].iloc[0]):,} & " + " & ".join(cells) + " \\\\")
    table("tab_p4", "lrccccc",
          "Labels & $n$ & Random forest & RF + self-training & MLP & MLP + pretraining & LightGBM",
          rows, "P4 on Davis (power, no lags): test nRMSE with a fraction of training labels "
          "(mean $\\pm$ std, 3 seeds; the labeled rows change with the seed). Best per row in bold.",
          "tab:p4")


# ── P5 ──────────────────────────────────────────────────────────────────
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
          "P5, Davis $\\rightarrow$ Amherst with $k$ labeled Amherst rows: test nRMSE "
          f"(mean $\\pm$ std, 3 seeds). Zero-shot (no Amherst labels): LightGBM "
          f"{pm(z.loc['zero_shot_lgbm', 'mean'], z.loc['zero_shot_lgbm', 'std'])}, MLP "
          f"{pm(z.loc['zero_shot_mlp', 'mean'], z.loc['zero_shot_mlp', 'std'])}. Ceiling "
          f"(LightGBM on all {int(ceil.k):,} Amherst training rows): "
          f"{pm(ceil['mean'], ceil['std'])}. Gain = baseline nRMSE $-$ transfer nRMSE "
          "(positive = transfer helped).", "tab:p5")


if __name__ == "__main__":
    for f in [t_data, t_amherst, t_p1, t_p2_same, t_p2_cross, t_p2_forecast, t_p2_history,
              t_p3, t_p4, t_p5]:
        f()

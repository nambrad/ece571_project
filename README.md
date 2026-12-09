# PV Power Prediction: ECE 571 Course Project

Five machine-learning problems on one solar dataset: classification (P1), regression
(P2), dimension reduction (P3), semi-supervised learning (P4), and transfer learning (P5).

The report is `report/ECE571___Project_Report.pdf` (LaTeX source in `report/`).
The presentation video is at https://www.youtube.com/watch?v=QJusd43eEBU, and its slides are
`report/presentation.pptx`.

## Setup

Tested on Windows 11 with Git Bash and Python 3.13 (see `requirements.txt` for exact
package versions).

```bash
python -m venv .venv
source .venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Data is not included in this repository.** Place the course file at:

```
data/raw/Further Consolidated Data, HnL.xlsx
```

## Reproduce every result

```bash
bash run_all.sh
```

This loads the Excel file, runs all self-tests, every experiment, and every figure,
rebuilds `results/results.csv`, and regenerates the report's tables and figures. Takes about 6 hours on a laptop CPU (keep it awake).

To check a rerun reproduces earlier numbers:

```bash
cp results/results.csv results_before.csv
bash run_all.sh
python -m experiments.compare_results results_before.csv results/results.csv
```

## Run one problem

All commands run from the project root. Sheets are named `city:start_year`, e.g.
`davis:11` (Davis 2011-16), `amhst:18` (Amherst 2018-20). `amhst:18:aligned` is Amherst
with its daylight-saving timestamp defect corrected (see "Data notes" below).

| Problem | Command | Main outputs |
|---|---|---|
| P1 classification | `python -m experiments.p1_classification` | `figures/p1/` confusion matrices |
| P2 regression | `python -m experiments.p2_same_city --sheets davis:11 amhst:18:aligned` | `results/predictions/` |
| P2 error analysis | `python -m experiments.p2_plots --sheet davis:11` | `figures/p2_*`, error breakdown CSV |
| P2 Amherst raw vs aligned | `python -m experiments.p2_compare_aligned` | `results/p2_amherst_raw_vs_aligned.csv` |
| P2 cross-city zero-shot | `python -m experiments.p2_cross_city` | `results/p2_cross_city_vs_same_city.csv` |
| P2 forecasting (last 12 steps -> next) | `python -m experiments.p2_forecast` | `figures/p2_*_lstm_forecast_learning_curve.png` |
| P2 3-year vs 6-year history | `python -m experiments.p2_history` | `results/p2_history_*.csv`, `figures/p2_history_*.png` |
| P3 dimension reduction | `python -m experiments.p3_reduction` | `figures/p3/`, `results/p3_*_summary.csv` |
| P4 semi-supervised | `python -m experiments.p4_semi_supervised` | `figures/p4/`, `results/p4_*_summary.csv` |
| P5 transfer | `python -m experiments.p5_transfer` | `figures/p5/`, `results/p5_*.csv` |
| Data diagnostics | `python -m experiments.p2_diagnose --sheet amhst:18` | alignment-by-month CSV |
| Report tables | `python report/make_tables.py` | `report/tables/*.tex` |
| Report figures | `python report/fig_clearsky.py`, `python report/fig_results.py` | `report/figures/` |

Each script's docstring lists its options.

## Repository layout

```
inspect_data.py load every sheet and cache it (first step of run_all.sh)
eda.py          exploratory data analysis and its figures
run_all.sh      rebuilds every result, figure, and report table
src/            shared library code
  features.py     feature engineering, feature sets, Amherst timestamp correction
  splits.py       chronological splits, train-only scaling, seeds
  labels.py       P1 labels (sky condition, generation regime) and leak guard
  metrics.py      metrics, confusion matrices, results logger
  nn.py           Keras network setup and two-phase training
  sequences.py    sliding windows for the forecasting models
experiments/    one script per experiment; each logs to results/runs.jsonl
data/splits/    saved train/val/test indices (committed)
results/        runs.jsonl (every run), results.csv (mean +/- std over 3 seeds)
figures/        all plots
report/         the report: PDF, LaTeX source, tables, figures, and the scripts that make them
notes/          working notes and decisions log, one file per topic
```

## Reproducibility

- **Seeds:** 0, 1, 2 for every experiment (`src/splits.py`, `SEEDS`). Results are reported
  as mean +/- std over the three.
- **Splits:** chronological, at day boundaries: first 70% train, next 10% validation,
  last 20% test. Exact indices are saved in `data/splits/*.json` and reused by every method.
- **No leakage:** scalers, capacity normalization, and regime cut points are fit on the
  training period only. The P1 sky task refuses feature sets containing irradiance or
  power (`src/labels.py`).
- **Traceability:** every logged run records the git commit of the code that produced it.

## Data notes

- Each day has 11 samples, 10:00-15:00 (not 14:30 as the assignment states).
- **Amherst timestamp defect:** on daylight-saving days the power data is in local clock
  time while the weather data is in standard time, a 60-minute offset. The
  `amhst:18:aligned` sheet corrects it; results are reported for both versions.
  Details: `notes/amherst_timestamp_fix.md`.

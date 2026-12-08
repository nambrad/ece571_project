#!/usr/bin/env bash
# Rebuild every result from the raw Excel file, in order.
# Run from the project root with the virtual environment active:
#     bash run_all.sh
# Takes about 6 hours on a laptop CPU (measured Dec 6; the neural networks are the slow part).
# Stops at the first error.
set -euo pipefail
export PYTHONIOENCODING=utf-8

# Refuse to run unless `python` is this project's own .venv (another project's
# environment can have most packages and silently give different results).
if ! python -c "import sys, pathlib; sys.exit(pathlib.Path(sys.prefix).resolve() != pathlib.Path('.venv').resolve())"; then
    echo "ERROR: python is not this project's .venv:"
    python -c "import sys; print('  ' + sys.prefix)"
    echo "Fix:  deactivate; source .venv/Scripts/activate   (then rerun)"
    exit 1
fi
echo "Python: $(python -c 'import sys; print(sys.version.split()[0], sys.prefix)')"

echo "== 1/5 Load the Excel file and cache every sheet =="
python inspect_data.py > results/sheet_summary.txt

echo "== 2/5 Self-tests (features, splits, labels, metrics) =="
python -m src.features > results/features_selftest.txt
python -m src.splits   > results/splits_selftest.txt
python -m src.labels   > results/labels_selftest.txt
python -m src.metrics  > results/metrics_selftest.txt

echo "== 3/5 Problem 2: same-city regression =="
python -m experiments.p2_same_city --sheets davis:11 amhst:18 amhst:18:aligned \
    huron:11 snt_barb:11 lajolla:11 > results/p2_same_city_output.txt
for s in davis:11 amhst:18 amhst:18:aligned; do
    python -m experiments.p2_plots --sheet "$s" > /dev/null
done
python -m experiments.p2_compare_aligned > results/p2_amherst_raw_vs_aligned.txt
python -m experiments.p2_cross_city > results/p2_cross_city_output.txt
python -m experiments.p2_forecast > results/p2_forecast_output.txt
python -m experiments.p2_history > results/p2_history_output.txt

echo "== 4/5 Problem 1: classification =="
python -m experiments.p1_classification > results/p1_output.txt

echo "== Problem 3: dimension reduction =="
python -m experiments.p3_reduction > results/p3_output.txt

echo "== Problem 4: semi-supervised =="
python -m experiments.p4_semi_supervised > results/p4_output.txt

echo "== Problem 5: transfer learning =="
python -m experiments.p5_transfer > results/p5_output.txt

echo "== 5/5 Summary =="
python -c "from src.metrics import summarize; summarize()"
python report/make_tables.py   # report tables from the new results
python report/fig_results.py     # report figures for P3-P5
echo
echo "Done. results/results.csv rebuilt; figures in figures/."

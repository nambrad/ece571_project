#!/usr/bin/env bash
# Rebuild every result from the raw Excel file, in order.
# Run from the project root with the virtual environment active:
#     bash run_all.sh
# Takes roughly 10-15 minutes on a laptop CPU. Stops at the first error.
set -euo pipefail
export PYTHONIOENCODING=utf-8

echo "== 1/5 Load the Excel file and cache every sheet =="
python inspect_data.py > results/sheet_summary.txt

echo "== 2/5 Self-tests (features, splits, labels, metrics) =="
python -m src.features > results/features_selftest.txt
python -m src.splits   > results/splits_selftest.txt
python -m src.labels   > results/labels_selftest.txt
python -m src.metrics  > results/metrics_selftest.txt

echo "== 3/5 Problem 2: same-city regression =="
python -m experiments.p2_same_city --sheets davis:11 amhst:18 amhst:18:aligned \
    > results/p2_same_city_output.txt
for s in davis:11 amhst:18 amhst:18:aligned; do
    python -m experiments.p2_plots --sheet "$s" > /dev/null
done
python -m experiments.p2_compare_aligned > results/p2_amherst_raw_vs_aligned.txt

echo "== 4/5 Problem 1: classification =="
python -m experiments.p1_classification > results/p1_output.txt

echo "== 5/5 Summary =="
python -c "from src.metrics import summarize; summarize()"
echo
echo "Done. results/results.csv rebuilt; figures in figures/."

#!/bin/sh
# Every experiment of the paper, in order of importance. Resumable: finished runs are skipped.
cd "$(dirname "$0")" || exit 1
PY=${PYTHON:-python}
run() { [ -f "../output_data/ca_runs/$1_$2.json" ] || $PY -u ca_experiment.py train --config "$1" --fold "$2" || exit 1; }
for c in temporal single; do for f in 0 1 2; do run $c $f; done; done
run temporal all; run single all
for c in temporal_concat temporal_nosar temporal_aug1 temporal_aug4 temporal_spring; do for f in 0 1 2; do run $c $f; done; done
$PY -u ca_experiment.py eval

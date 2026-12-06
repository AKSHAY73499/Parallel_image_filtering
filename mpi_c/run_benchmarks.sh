#!/usr/bin/env bash
set -euo pipefail

# Reproduces Section V-E experimental procedure from the paper.
# Usage: ./run_benchmarks.sh [H] [W] [K] [REPEATS]
H=${1:-4096}
W=${2:-4096}
K=${3:-3}
REPEATS=${4:-5}
OUT="results_c.csv"

mpicc -O2 -o pfilter pfilter.c -lm

echo "H,W,K,p,mode,kernel,border,t_scatter,t_halo,t_compute,t_filter,t_gather,t_total,load_imbalance,mismatches" > "$OUT"

for p in 1 2 4 8; do
  for run in $(seq 1 "$REPEATS"); do
    mpirun -np "$p" ./pfilter "$H" "$W" "$K" --verify >> "$OUT"
  done
done

echo "Saved C/MPI benchmark results to $OUT"

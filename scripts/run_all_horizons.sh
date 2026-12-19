#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode="${1:-}"
if [[ "$mode" != train-evodg && "$mode" != train-baselines && "$mode" != ablate && "$mode" != svm && "$mode" != shuffle ]]; then
  echo "Usage: bash scripts/run_all_horizons.sh {train-evodg|train-baselines|ablate|svm|shuffle} [additional options]" >&2
  exit 2
fi
shift
# The caller may choose the model/configurations explicitly; defaults match the revised local protocol.
extra=()
case "$mode" in
  train-evodg) extra=(--model EvoDG --num-repeats 3 --num-epochs 50) ;;
  train-baselines) extra=(--num-repeats 3 --num-epochs 50) ;;
  ablate) extra=(--groups all --num-repeats 1 --num-epochs 50) ;;
  shuffle) extra=(--model EvoDG --num-repeats 3 --num-epochs 50) ;;
esac
files=(spilit_full_loop spilit_long_loop spilit_longer_loop)
intervals=(0-4s 4-8s 8-12s)
for i in 0 1 2; do
  file="Data/${files[$i]}.mat"
  [[ -f "$file" ]] || { echo "Missing $file" >&2; exit 1; }
  # A separate boundary JSON for each MAT file may be supplied using BOUNDARY_DIR.
  boundary=()
  if [[ -n "${BOUNDARY_DIR:-}" ]]; then
    b="$BOUNDARY_DIR/${files[$i]}.json"
    [[ -f "$b" ]] || { echo "Missing $b" >&2; exit 1; }
    boundary=(--boundary-json "$b")
  fi
  python -u run.py "$mode" --mat-file "$file" --interval "${intervals[$i]}" --car-drone-ind 1 2 --sfreq 50 --output-dir "results/$mode" --resume "${extra[@]}" "${boundary[@]}" "$@"
done

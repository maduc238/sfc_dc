#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
# Each simulation uses one numerical-library thread; --jobs controls parallel runs.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

SFC_PYTHON="${SFC_PYTHON:-python}"
if [[ $# -ge 1 && "$1" != -* ]]; then
  exec "$SFC_PYTHON" main.py --config "$@"
fi
if [[ $# == 0 || "$1" == --help || "$1" == -h ]]; then
  printf '%s\n' 'Usage: bash run.sh --config configs/experiments/distributed_study.yaml' \
    'A suite YAML runs all its scenarios and writes the comparison report.' \
    '--validate-only checks the config and exits before simulation.' \
    'A scenario YAML runs just that scenario. A baseline YAML runs one simulation.' \
    'A packing benchmark YAML compares solvers on captured cases. Use --replay <campaign-directory> to reuse them.' \
    'To continue an interrupted evaluation, add --resume <campaign-directory>.'
  exit 0
fi
for SFC_ARGUMENT in "$@"; do
  case "$SFC_ARGUMENT" in
    --config|--config=*) exec "$SFC_PYTHON" main.py "$@" ;;
    --configs|--configs=*) exec "$SFC_PYTHON" -m virne.distributed.hybrid.benchmark "$@" ;;
  esac
done

exec "$SFC_PYTHON" -m virne.distributed.experiments "$@"

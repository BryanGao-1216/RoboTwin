#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export PYTHONWARNINGS=ignore::UserWarning
if [[ ${1:-bench_same} == bench_same || ${1:-} == *.yml || ${1:-} == *.yaml ]]; then
    if (( $# > 2 )); then echo "Usage: bash collect_data.sh bench_same [GPU]" >&2; exit 2; fi
    config=${1:-bench_same}
    if [[ $config == bench_same ]]; then config=env_cfg/bench_same.yml; fi
    export CUDA_VISIBLE_DEVICES="${2:-${CUDA_VISIBLE_DEVICES:-0}}"
    exec python -u scripts/collect_bench_same.py "$config"
fi
if (( $# != 3 )); then echo "Usage: bash collect_data.sh TASK CONFIG GPU" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES="$3"
python scripts/collect_data.py "$1" "$2"
rm -rf -- "data/$2/$1"/*/.cache

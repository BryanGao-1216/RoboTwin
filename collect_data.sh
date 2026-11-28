#!/usr/bin/env bash

cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONWARNINGS=ignore::UserWarning

python -u scripts/collect_data.py \
  --config env_cfg/bench_same.yml \
  "$@"

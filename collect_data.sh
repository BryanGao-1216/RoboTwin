#!/usr/bin/env bash

cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore::UserWarning

CUDA_VISIBLE_DEVICES=0 python -u scripts/collect_data.py \
  --config env_cfg/bench_exp.yml \
  --shard-index 0 \
  --num-shards 1 \
  "$@" &

wait
#!/usr/bin/env bash

cd "$(dirname "$0")" || exit 1
export PYTHONWARNINGS=ignore::UserWarning

CUDA_VISIBLE_DEVICES=0 python -u scripts/collect_data.py \
  --config env_cfg/bench_same.yml \
  --shard-index 0 \
  --num-shards 2 \
  "$@" &

CUDA_VISIBLE_DEVICES=1 python -u scripts/collect_data.py \
  --config env_cfg/bench_same.yml \
  --shard-index 1 \
  --num-shards 2 \
  "$@" &

wait
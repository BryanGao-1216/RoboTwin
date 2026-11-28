#!/usr/bin/env bash

cd "$(dirname "$0")"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/home/gaowenbin/workspace/datasets/robotwin-same}"

python scripts/transform_lerobot_v30_format.py \
  --config env_cfg/bench_exp.yml \
  --episode_num 3 \
  --repo_id robotwin_bench_exp_v30
  "$@"

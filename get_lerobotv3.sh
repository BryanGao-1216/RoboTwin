#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-/home/gaowenbin/workspace/datasets/robotwin-same}"

config=env_cfg/bench_same.yml
case "${1:-}" in
    *.yml|*.yaml) config=$1; shift ;;
    ""|-*) ;;
    *) exec python XPolicyLab/scripts/transform_lerobot_v30_format.py "$@" ;;
esac
exec python XPolicyLab/scripts/transform_lerobot_v30_format.py \
    --bench-same-config "$config" --repo_id robotwin_bench_same_v30 "$@"

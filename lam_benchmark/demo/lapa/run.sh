#!/usr/bin/env bash
set -euo pipefail

# End-to-end LAPA LAQ demo on lam_benchmark (build-manifest -> extract -> score).
# Usage:
#   LAPA_CKPT=/path/to/laq_openx.pt \
#   DATASET_ROOT=/home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30 \
#   bash lam_benchmark/demo/lapa/run.sh

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DATASET_ROOT="${DATASET_ROOT:-/home/gaowenbin/workspace/datasets/robotwin-same/robotwin_bench_same_piper_v30}"
LAPA_CKPT="${LAPA_CKPT:?Please set LAPA_CKPT=/path/to/laq_openx.pt}"
REPRESENTATION="${REPRESENTATION:-quantized}"   # quantized | pre_quant
BATCH_SIZE="${BATCH_SIZE:-32}"

MANIFEST_DIR="${MANIFEST_DIR:-lam_benchmark/manifests/bench_same_piper_v1}"
CACHE_PATH="${CACHE_PATH:-lam_benchmark/cache/lapa_${REPRESENTATION}.npz}"
RESULT_DIR="${RESULT_DIR:-lam_benchmark/results/lapa_${REPRESENTATION}}"

if [ ! -f "${MANIFEST_DIR}/manifest.npz" ]; then
  python -m lam_benchmark.evaluate build-manifest \
    --dataset-root "${DATASET_ROOT}" \
    --out-dir "${MANIFEST_DIR}"
fi

python -m lam_benchmark.evaluate extract \
  --dataset-root "${DATASET_ROOT}" \
  --manifest-dir "${MANIFEST_DIR}" \
  --adapter lam_benchmark.demo.lapa.adapter:LAPAAdapter \
  --adapter-kwargs "{\"checkpoint\": \"${LAPA_CKPT}\", \"representation\": \"${REPRESENTATION}\"}" \
  --out "${CACHE_PATH}" \
  --batch-size "${BATCH_SIZE}"

python -m lam_benchmark.evaluate score \
  --manifest-dir "${MANIFEST_DIR}" \
  --features "${CACHE_PATH}" \
  --out-dir "${RESULT_DIR}"

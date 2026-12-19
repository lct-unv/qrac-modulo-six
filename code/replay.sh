#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../data"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/pp5_{bounds,compare}{,.log}; rmdir "$tmp"' EXIT
for job in pp5_bounds pp5_compare; do
  nvcc -std=c++17 -O3 -arch=sm_90 --fmad=false "../code/$job.cu" -o "$tmp/$job"
  "$tmp/$job" > "$tmp/$job.log"
  cmp "$job.log" "$tmp/$job.log"
  tail -1 "$tmp/$job.log"
done

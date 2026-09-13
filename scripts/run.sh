#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "Usage: bash scripts/run.sh /path/to/DPVO --videos-root /path/to/input --output-root /path/to/output" >&2
  exit 1
fi
runtime_dir="$(cd -- "$1" && pwd)"
shift

exec python "$runtime_dir/scripts/run_climb_submission.py" \
  --network "$runtime_dir/ckpt/dpvo.pth" \
  --config "$runtime_dir/config/asd_vo.yaml" \
  --runs 1 2 3 4 5 \
  --base-seed 12345 \
  --scale 0.5 \
  --undistort fisheye \
  "$@"

#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../../.." && pwd)"
if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <suite> <policy> <backbone> <ratio> <seeds> [method] [sigma] [start_stage] [gpu_ids]" >&2
  exit 2
fi
export TRAIN_RATIO="$4"
export SEEDS="$5"
export MCC_METHOD="${6:-mcc}"
export MCC_SIGMA="${7:-0.5}"
export VISIBLE_GPUS="${9:-0,1,2,3}"
exec bash "$repo_root/scripts/all/libero/train/train_libero_mcc.sh" "$3" "$1"

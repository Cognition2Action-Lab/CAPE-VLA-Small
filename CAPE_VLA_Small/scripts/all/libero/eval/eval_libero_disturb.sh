#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo_root"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <stage_dir> [clean|single|mixed|unseen|all] [Hydra overrides]" >&2
  exit 2
fi
stage_dir="$1"
category="${2:-all}"
if (( $# >= 2 )); then shift 2; else shift; fi
exec bash "$repo_root/libero_exp/scripts/eval/eval_libero_disturb.sh" \
  "$stage_dir" "$category" low False "$@"

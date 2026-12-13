#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo_root"

checkpoint="${1:?Pass the path to final_model/pytorch_model.pt}"
suite="${2:?Pass a LIBERO suite or libero_all}"
shift 2

libero_home="${LIBERO_HOME:-}"
if [[ -z "$libero_home" || ! -d "$libero_home" ]]; then
  echo "Set LIBERO_HOME to the LIBERO checkout before evaluation." >&2
  exit 1
fi
export LIBERO_HOME="$libero_home"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$libero_home/libero}"
export PYTHONPATH="$repo_root:$libero_home${PYTHONPATH:+:$PYTHONPATH}"

case "$suite" in
  libero_all) suites=(libero_goal libero_spatial libero_object libero_10) ;;
  libero_goal|libero_spatial|libero_object|libero_10|libero_90) suites=("$suite") ;;
  *) echo "Unknown suite: $suite" >&2; exit 2 ;;
esac

run_dir="$(dirname "$(dirname "$checkpoint")")"
for file in "$checkpoint" "$run_dir/config.yaml" "$run_dir/dataset_statistics.json"; do
  [[ -f "$file" ]] || { echo "Missing evaluation input: $file" >&2; exit 1; }
done

log_path="$run_dir/eval/$(basename "$(dirname "$checkpoint")")/$(basename "$checkpoint" .pt)"
for task_suite in "${suites[@]}"; do
  python -m examples.LIBERO.eval_libero_noise_direct \
    --args.pretrained-path "$checkpoint" \
    --args.task-suite-name "$task_suite" \
    --args.log-path "$log_path" \
    "$@"
done

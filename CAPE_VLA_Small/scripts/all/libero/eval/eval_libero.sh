#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <stage_dir|model_final.ckpt> <libero_suite|libero_all> [Hydra overrides]" >&2
  exit 2
fi
checkpoint="$1"
suite="$2"
shift 2
if [[ -f "$checkpoint" ]]; then
  [[ "$(basename "$checkpoint")" == model_final.ckpt ]] || {
    echo "Pass a stage directory or model_final.ckpt." >&2; exit 2;
  }
  checkpoint="$(dirname "$checkpoint")"
fi
[[ -d "$checkpoint" ]] || { echo "Missing stage directory: $checkpoint" >&2; exit 1; }
checkpoint="$(cd -- "$checkpoint" && pwd)"
for file in "$checkpoint/config.yaml" "$checkpoint/model_final.ckpt"; do
  [[ -f "$file" ]] || { echo "Missing evaluation input: $file" >&2; exit 1; }
done
case "$suite" in
  libero_all) suites=(libero_goal libero_spatial libero_object libero_10) ;;
  libero_goal|libero_spatial|libero_object|libero_10|libero_90) suites=("$suite") ;;
  *) echo "Unknown suite: $suite" >&2; exit 2 ;;
esac
if [[ -n "${LIBERO_HOME:-}" ]]; then
  export PYTHONPATH="$LIBERO_HOME:$PYTHONPATH"
fi
if [[ -z "${CONDA_PREFIX:-}" && -n "${CONDA_ENV:-}" ]]; then
  source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
  conda activate "$CONDA_ENV"
fi
source "$repo_root/libero_exp/scripts/eval/_libero_disturb_common.sh"

for task_suite in "${suites[@]}"; do
  condition=clean
  visual_noise=""
  action_noise=""
  environment_noise=""
  for arg in "$@"; do
    normalized="${arg#++}"
    normalized="${normalized#+}"
    case "$normalized" in
      eval.noise_condition=*) condition="${normalized#*=}" ;;
      eval.visual_noise=*) visual_noise="${normalized#*=}" ;;
      eval.action_noise=*) action_noise="${normalized#*=}" ;;
      eval.environment_noise=*) environment_noise="${normalized#*=}" ;;
    esac
  done
  case_label="${condition}_${visual_noise:-none}_${action_noise:-none}_${environment_noise:-none}_low"
  run_disturbance_eval "$checkpoint" "eval/$task_suite" False \
    "$case_label" "$condition" low "$visual_noise" "$action_noise" "$environment_noise" \
    "$@" "data.env_name=$task_suite" "env.env_name=$task_suite" \
    "data.noise=false" "eval.eval_all=False"
done

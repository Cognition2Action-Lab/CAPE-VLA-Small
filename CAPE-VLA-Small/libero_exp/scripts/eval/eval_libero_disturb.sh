#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    if [[ -n "${CONDA_EXE:-}" ]]; then
        CONDA_SH="${CONDA_SH:-$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh}"
    else
        CONDA_SH="${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
    fi
    if [[ -f "${CONDA_SH}" ]]; then
        source "${CONDA_SH}"
    fi
    conda activate "${CONDA_ENV:-vla_tmee_small}"
fi

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${SCRIPT_DIR}/_libero_disturb_common.sh"

LOAD_PATH=${1:-}
DISTURB_CATEGORY=${2:-single}
SEVERITY_FILTER=${3:-low}
EVAL_ALL=${4:-False}

if [[ -z "${LOAD_PATH}" ]]; then
    echo "Usage: $0 <load_path> [disturb_category=single] [severity=low] [eval_all=False]"
    echo "disturb_category: clean | single | observation | image | action | env | environment | unseen | mixed | all"
    echo "Extra Hydra overrides are forwarded, e.g.: env.num_env_rollouts=12 'train.train_gpus=[0]'"
    exit 1
fi

if [[ ! -f "${LOAD_PATH}/config.yaml" ]]; then
    echo "Config not found: ${LOAD_PATH}/config.yaml"
    exit 1
fi

build_eval_cases "${DISTURB_CATEGORY}" "${SEVERITY_FILTER}"

CASE_ROOT="eval_results_disturb/$(normalize_disturb_category "${DISTURB_CATEGORY}")"

for case_item in "${EVAL_CASES[@]}"; do
    IFS='|' read -r case_label condition severity visual_noise action_noise environment_noise <<< "${case_item}"
    run_disturbance_eval \
        "${LOAD_PATH}" \
        "${CASE_ROOT}" \
        "${EVAL_ALL}" \
        "${case_label}" \
        "${condition}" \
        "${severity}" \
        "${visual_noise}" \
        "${action_noise}" \
        "${environment_noise}" \
        "${@:5}"
done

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

ENV_NAME=${1:-}
CONFIG_NAME=${2:-transformer}
METHOD=${3:-mcc}
SEED_SPEC=${4:-0}
STAGE_TAG=${5:-stage4_recovery_random}
DISTURB_CATEGORY=${6:-single}
SEVERITY_FILTER=${7:-low}
EVAL_ALL=${8:-False}
SIGMA=${9:-0.5}

if [[ -z "${ENV_NAME}" ]]; then
    echo "Usage: $0 <env_name|libero_all_split> [config_name=transformer] [method=mse|mcc|rsht] [seed_or_seed_list=0] [stage=stage4_recovery_random] [disturb_category=single] [severity=low] [eval_all=False] [sigma=0.5]"
    echo "Extra Hydra overrides are forwarded, e.g.: env.num_env_rollouts=12 'train.train_gpus=[0]'"
    exit 1
fi

case "${ENV_NAME}" in
    libero_all_split|all)
        ENVS=("libero_spatial" "libero_object" "libero_goal" "libero_10")
        ;;
    *)
        ENVS=("${ENV_NAME}")
        ;;
esac

case "${METHOD}" in
    mse)
        POLICY_NAME=bc_policy
        METHOD_GROUP=baseline_mse
        ;;
    mcc|simple)
        POLICY_NAME=bc_mcc_policy
        METHOD_GROUP=baseline_mcc
        ;;
    rsht|rs-ht-mcc|rs_ht_mcc)
        POLICY_NAME=bc_mcc_policy
        METHOD_GROUP=baseline_rsht_mcc
        ;;
    *)
        echo "Unknown method: ${METHOD}. Expected mse, mcc, or rsht."
        exit 1
        ;;
esac

build_eval_cases "${DISTURB_CATEGORY}" "${SEVERITY_FILTER}"
CASE_ROOT_BASE="eval_results_scrt_disturb/${STAGE_TAG}/$(normalize_disturb_category "${DISTURB_CATEGORY}")"

IFS=',' read -r -a SEED_ARRAY <<< "${SEED_SPEC}"
if [[ "${#SEED_ARRAY[@]}" -lt 1 ]]; then
    echo "No seed is specified."
    exit 1
fi

for seed_item in "${SEED_ARRAY[@]}"; do
    CURRENT_SEED="$(echo "${seed_item}" | xargs)"
    if [[ -z "${CURRENT_SEED}" ]]; then
        echo "Encountered an empty seed entry in '${SEED_SPEC}'."
        exit 1
    fi

    for suite_name in "${ENVS[@]}"; do
        if [[ "${METHOD}" == "mse" ]]; then
            LOAD_PATH="./outputs/libero_scrt/${POLICY_NAME}/${CONFIG_NAME}/${suite_name}/ratio1.0/${METHOD_GROUP}/seed${CURRENT_SEED}/${STAGE_TAG}"
        else
            LOAD_PATH="${OUTPUT_ROOT:-./outputs/libero_scrt_low}/${POLICY_NAME}/${CONFIG_NAME}/${suite_name}/ratio${TRAIN_RATIO:-1.0}/${METHOD_GROUP}/sigma${SIGMA}/seed${CURRENT_SEED}/${STAGE_TAG}"
        fi

        if [[ ! -f "${LOAD_PATH}/config.yaml" ]]; then
            echo "SCRT stage config not found: ${LOAD_PATH}/config.yaml"
            exit 1
        fi

        CASE_ROOT="${CASE_ROOT_BASE}/seed${CURRENT_SEED}"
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
                "${@:10}"
        done
    done
done

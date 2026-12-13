#!/bin/bash

export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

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

POLICY_NAME=$1          # e.g. bc_mcc_policy
CONFIG_NAME=$2          # e.g. transformer
TRAIN_RATIO=$3
SEED_SPEC=$4            # single seed like 0, or comma-separated seeds like 1,2,3
MCC_SIGMA=$5
MCC_METHOD=${6:-simple}
VISIBLE_GPUS=${7:-0,1,2,3}

ENVS=("libero_spatial" "libero_object" "libero_goal" "libero_10")
MI=1e-3
MINE=0.1

case "${MCC_METHOD}" in
    simple|mcc)
        MCC_TYPE=mcc
        ;;
    rsht|rs-ht-mcc|rs_ht_mcc)
        MCC_TYPE=rs-ht-mcc
        ;;
    *)
        echo "Unknown MCC method: ${MCC_METHOD}. Expected simple or rsht."
        exit 1
        ;;
esac

IFS=',' read -r -a SEED_ARRAY <<< "${SEED_SPEC}"
if [ "${#SEED_ARRAY[@]}" -lt 1 ]; then
    echo "No seed is specified."
    exit 1
fi

IFS=',' read -r -a GPU_ARRAY <<< "${VISIBLE_GPUS}"
GPU_COUNT=${#GPU_ARRAY[@]}

if [ "${GPU_COUNT}" -lt 1 ]; then
    echo "No GPU is specified."
    exit 1
fi

LOCAL_GPU_IDS="[0"
for ((i=1; i<GPU_COUNT; i++)); do
    LOCAL_GPU_IDS+=",${i}"
done
LOCAL_GPU_IDS+="]"

echo "Using physical GPUs: ${VISIBLE_GPUS}"
echo "Using local GPU ids : ${LOCAL_GPU_IDS}"
echo "MCC type           : ${MCC_TYPE}"
echo "Seed list          : ${SEED_SPEC}"

for seed_item in "${SEED_ARRAY[@]}"; do
    CURRENT_SEED="$(echo "${seed_item}" | xargs)"
    if [ -z "${CURRENT_SEED}" ]; then
        echo "Encountered an empty seed entry in '${SEED_SPEC}'."
        exit 1
    fi

    echo "============================================================"
    echo "Start experiment set for seed ${CURRENT_SEED}"
    echo "============================================================"

    for ENV_NAME in "${ENVS[@]}"; do
        echo "============================================================"
        echo "Start training ${ENV_NAME} (seed=${CURRENT_SEED})"
        echo "============================================================"

        CUDA_VISIBLE_DEVICES=${VISIBLE_GPUS} python train_libero.py \
            --config-path=libero_exp/configs/${POLICY_NAME} \
            --config-name=${CONFIG_NAME} \
            data.env_name=${ENV_NAME} \
            train.seed=${CURRENT_SEED} \
            data.train_ratio=${TRAIN_RATIO} \
            train.sigma=${MCC_SIGMA} \
            train.mcc_type=${MCC_TYPE} \
            train.mine_mi_loss_scale=${MINE} \
            train.mi_loss_scale=${MI} \
            train.train_gpus="${LOCAL_GPU_IDS}"

        if [ $? -ne 0 ]; then
            echo "Training failed on ${ENV_NAME} with seed ${CURRENT_SEED}."
            exit 1
        fi
    done
done

echo "All requested LIBERO subsets finished for all seeds."

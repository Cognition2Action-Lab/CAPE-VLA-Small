#!/usr/bin/env bash

# export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLdispatch.so.0      # if libgpu_partition.so confilts with gym and robosuite
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
# export MUJOCO_GL=egl
# export PYOPENGL_PLATFORM=egl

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

ENV_NAME=$1             # ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
POLICY_NAME=$2          # bc_mcc_policy
CONFIG_NAME=$3          # backbone_name: ['dp', 'rnn', 'transformer']
TRAIN_RATIO=$4         
SEED=$5
mcc_lambda=$6
mcc_sigma=$7
MCC_METHOD=${8:-simple}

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

# bash libero_exp/scripts/train/base/main_libero_mcc.sh 'libero_spatial' 'bc_mcc_policy' 'transformer' 1.0 0 1.0 0.1 rsht

python train_libero.py \
    --config-path=libero_exp/configs/${POLICY_NAME} \
    --config-name=${CONFIG_NAME} \
    data.env_name=${ENV_NAME} \
    train.seed=${SEED} \
    data.train_ratio=${TRAIN_RATIO} \
    train.mcc_weight=${mcc_lambda} \
    train.sigma=${mcc_sigma} \
    train.mcc_type=${MCC_TYPE} \
    train.mine_mi_loss_scale=${MINE} \
    train.mi_loss_scale=${MI}

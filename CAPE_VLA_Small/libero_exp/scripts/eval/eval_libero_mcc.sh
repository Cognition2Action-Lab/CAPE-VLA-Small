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

LOAD_PATH=$1
EVAL_ALL=$2

python eval_libero.py \
    --config-path=${LOAD_PATH} \
    --config-name=config.yaml \
    eval.load_path=${LOAD_PATH} \
    eval.eval_all=${EVAL_ALL} \
    "${@:3}" \
    ++eval.noise_severity=low \
    data.noise=false

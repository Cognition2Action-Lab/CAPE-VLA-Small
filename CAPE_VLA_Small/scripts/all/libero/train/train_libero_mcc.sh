#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
export WANDB_MODE=disabled
export PYTHONNOUSERSITE=1

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <transformer|rnn|dp> <libero_suite|libero_all_split>" >&2
  exit 2
fi
backbone="$1"
case "$backbone" in
  transformer|rnn|dp) ;;
  *) echo "Unknown backbone: $backbone" >&2; exit 2 ;;
esac
case "$2" in
  libero_all_split|all) suites=(libero_spatial libero_object libero_goal libero_10) ;;
  libero_spatial|libero_object|libero_goal|libero_10|libero_90) suites=("$2") ;;
  *) echo "Unknown suite: $2" >&2; exit 2 ;;
esac

if [[ -z "${CONDA_PREFIX:-}" && -n "${CONDA_ENV:-}" ]]; then
  source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}"
  conda activate "$CONDA_ENV"
fi

seed_spec="${SEEDS:-0}"
visible_gpus="${VISIBLE_GPUS:-0}"
train_ratio="${TRAIN_RATIO:-1.0}"
mcc_sigma="${MCC_SIGMA:-0.5}"
mcc_weight="${MCC_WEIGHT:-0.5}"
output_root="${OUTPUT_ROOT:-$repo_root/outputs/libero_scrt_low}"
case "${MCC_METHOD:-mcc}" in
  mcc|simple) mcc_type=mcc; method_group=baseline_mcc ;;
  rsht|rs-ht-mcc|rs_ht_mcc) mcc_type=rs-ht-mcc; method_group=baseline_rsht_mcc ;;
  *) echo "Unknown MCC method: $MCC_METHOD" >&2; exit 2 ;;
esac
IFS=',' read -r -a seeds <<< "$seed_spec"
IFS=',' read -r -a gpu_ids <<< "$visible_gpus"
if (( ${#seeds[@]} == 0 || ${#gpu_ids[@]} == 0 )); then
  echo "SEEDS and VISIBLE_GPUS must contain at least one id." >&2
  exit 2
fi
for seed in "${seeds[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "Invalid seed: $seed" >&2; exit 2; }
done
local_gpu_ids="["
for index in "${!gpu_ids[@]}"; do
  [[ "${gpu_ids[index]}" =~ ^[0-9]+$ ]] || { echo "Invalid GPU id: ${gpu_ids[index]}" >&2; exit 2; }
  local_gpu_ids+="${index},"
done
local_gpu_ids="${local_gpu_ids%,}]"

stages=(stage1_clean stage2_atomic_random stage3_compositional_random stage4_recovery_random)
epochs=("${STAGE1_EPOCHS:-5}" "${STAGE2_EPOCHS:-10}" "${STAGE3_EPOCHS:-20}" "${STAGE4_EPOCHS:-15}")
for count in "${epochs[@]}"; do
  [[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid stage length: $count" >&2; exit 2; }
done
noise_args=(
  "data.stochastic_visual_noise_types=[blur,image_shift,enhanced_color_jitter,image_rotation]"
  "data.stochastic_action_noise_types=[gaussian,impulse,uniform,salt_pepper]"
  "data.stochastic_environment_noise_types=[shadow,object_occlusion]"
  "data.stochastic_noise_severities=[low]"
  data.stochastic_default_severity=low
  data.action_noise_severity=low
  data.environment_noise_severity=low
  data.stochastic_visual_modality_weight=1.0
  data.stochastic_action_modality_weight=1.0
  data.stochastic_environment_modality_weight=1.0
  data.action_noise_apply_to_output=true
)

for seed in "${seeds[@]}"; do
  for suite in "${suites[@]}"; do
    suite_root="$output_root/bc_mcc_policy/$backbone/$suite/ratio$train_ratio/$method_group/sigma$mcc_sigma/seed$seed"
    checkpoint=""
    target_epochs=0
    train_remaining=false
    for index in "${!stages[@]}"; do
      stage="${stages[index]}"
      target_epochs=$((target_epochs + epochs[index]))
      stage_dir="$suite_root/$stage"
      final_checkpoint="$stage_dir/model_final.ckpt"
      if [[ "$train_remaining" == false && -f "$final_checkpoint" ]]; then
        checkpoint="$final_checkpoint"
        continue
      fi
      train_remaining=true
      case "$stage" in
        stage1_clean) args=(data.stochastic_noise_mode=fixed) ;;
        stage2_atomic_random)
          args=("${noise_args[@]}" data.stochastic_noise_mode=single) ;;
        stage3_compositional_random)
          args=("${noise_args[@]}" data.stochastic_noise_mode=compositional
            data.stochastic_tri_modal_probability=0.1) ;;
        stage4_recovery_random)
          args=("${noise_args[@]}" data.stochastic_noise_mode=compositional
            data.stochastic_clean_probability=0.9) ;;
      esac
      if [[ -n "$checkpoint" ]]; then
        args+=(train.resume=true "train.resume_path=$checkpoint" train.resume_optimizer=false)
      fi
      echo "Training $backbone on $suite, seed $seed, $stage (${epochs[index]} epochs)"
      CUDA_VISIBLE_DEVICES="$visible_gpus" python train_libero.py \
        "--config-path=libero_exp/configs/bc_mcc_policy" \
        "--config-name=$backbone" \
        "hydra.run.dir=$stage_dir" \
        "data.env_name=$suite" \
        "data.train_ratio=$train_ratio" \
        data.noise=false \
        data.enable_action_noise=false \
        data.enable_environment_noise=false \
        "train.seed=$seed" \
        "train.n_epochs=$target_epochs" \
        "train.train_gpus=$local_gpu_ids" \
        "train.sigma=$mcc_sigma" \
        "train.mcc_weight=$mcc_weight" \
        "train.mcc_type=$mcc_type" \
        train.mine_mi_loss_scale=0.1 \
        train.mi_loss_scale=1e-3 \
        wandb.use_wandb=false \
        "${args[@]}"
      [[ -f "$final_checkpoint" ]] || { echo "Missing stage checkpoint: $final_checkpoint" >&2; exit 1; }
      checkpoint="$final_checkpoint"
    done
    echo "Completed $backbone on $suite, seed $seed: $checkpoint"
  done
done

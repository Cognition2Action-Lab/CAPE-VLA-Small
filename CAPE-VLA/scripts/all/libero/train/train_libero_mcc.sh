#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "$script_dir/../../../.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"

export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_TIMEOUT=1000
export action_input_dim=2
export WANDB_MODE=disabled
export PYTHONNOUSERSITE=1

para_type=2B
run_prefix=cape_vla
method_group=ac_mcc
base_vlm_dir="${BASE_VLM:-$repo_root/playground/pretrained_models/Qwen3-VL-2B-Instruct}"
data_root_dir="${DATA_ROOT:-$repo_root/playground/Datasets/LEROBOT_LIBERO_DATA}"
output_root="${OUTPUT_ROOT:-$repo_root/outputs}"
num_processes="${NUM_PROCESSES:-8}"
per_device_batch_size="${BATCH_PER_DEVICE:-16}"
global_batch_size=$((per_device_batch_size * num_processes))
stages=(stage1_clean stage2_atomic_random stage3_compositional_random stage4_recovery_random)
steps=(6000 12000 9000 9000)
noise_args=(
  --datasets.vla_data.stochastic_visual_noise_types blur,image_shift,enhanced_color_jitter,image_rotation
  --datasets.vla_data.stochastic_action_noise_types gaussian,impulse,uniform,salt_pepper
  --datasets.vla_data.stochastic_environment_noise_types shadow,object_occlusion
  --datasets.vla_data.stochastic_visual_modality_weight 1.0
  --datasets.vla_data.stochastic_action_modality_weight 1.0
  --datasets.vla_data.stochastic_environment_modality_weight 1.0
  --datasets.vla_data.action_noise_apply_to_output true
)

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 pi <libero_suite>" >&2
  exit 2
fi
model_name="$1"
case "$model_name" in
  pi) model_type=QwenPI ;;
  *) echo "Unknown model: $model_name (supported: pi)" >&2; exit 2 ;;
esac
case "$2" in
  libero_all_split) suites=(libero_goal libero_object libero_spatial libero_10) ;;
  libero_goal|libero_object|libero_spatial|libero_10|libero_all) suites=("$2") ;;
  *) echo "Unknown suite: $2" >&2; exit 2 ;;
esac

if ! command -v accelerate >/dev/null 2>&1; then
  echo "accelerate is not installed in the active Python environment." >&2
  exit 1
fi
if [[ ! -d "$base_vlm_dir" ]]; then
  echo "Base model directory does not exist: $base_vlm_dir" >&2
  exit 1
fi
if [[ ! -d "$data_root_dir" ]]; then
  echo "LIBERO dataset directory does not exist: $data_root_dir" >&2
  exit 1
fi

run_stage() {
  local stage_root="$1" run_id="$2" stage_steps="$3" libero_suite="$4"
  shift 4
  accelerate launch \
    --config_file cape_vla/config/deepseeds/deepspeed_zero2.yaml \
    --num_processes ${num_processes} \
    cape_vla/training/train_cape_vla.py \
    --config_yaml ./cape_vla/config/training/libero.yaml \
    --framework.name ${model_type} \
    --framework.qwenvl.base_vlm "${base_vlm_dir}" \
    --framework.action_model.action_model_type DiT-B \
    --datasets.vla_data.data_root_dir "${data_root_dir}" \
    --datasets.vla_data.data_mix ${libero_suite} \
    --datasets.vla_data.per_device_batch_size ${per_device_batch_size} \
    --trainer.freeze_modules "" \
    --trainer.max_train_steps "$stage_steps" \
    --trainer.save_interval 60000 \
    --trainer.logging_frequency 100 \
    --trainer.eval_interval "$stage_steps" \
    --trainer.num_warmup_steps 5000 \
    --trainer.learning_rate.qwen_vl_interface 1e-5 \
    --trainer.learning_rate.action_model 1e-4 \
    --run_root_dir "${stage_root}" \
    --run_id "${run_id}" \
    --wandb_project cape-vla \
    --enable_mcc true \
    --sigma 10.0 \
    "$@"
}

for libero_suite in "${suites[@]}"; do
  suite_root="$output_root/$model_name/$para_type/$libero_suite/$method_group"
  roots=()
  checkpoints=()
  checkpoint=""
  next_stage=0
  for i in "${!stages[@]}"; do
    stage="${stages[i]}"
    roots[i]="$suite_root/$stage/bs${global_batch_size}_steps${steps[i]}"
    ids[i]="${run_prefix}_${method_group}_$stage"
    checkpoints[i]="${roots[i]}/${ids[i]}/final_model/pytorch_model.pt"
    if [[ -f "${checkpoints[i]}" ]]; then
      checkpoint="${checkpoints[i]}"
      next_stage=$((i + 1))
    else
      break
    fi
  done

  if (( next_stage == ${#stages[@]} )); then
    echo "Completed $model_name on $libero_suite: $checkpoint"
    continue
  fi

  for ((i=next_stage; i<${#stages[@]}; i++)); do
    case "${stages[i]}" in
      stage1_clean)
        args=() ;;
      stage2_atomic_random)
        args=("${noise_args[@]}" --datasets.vla_data.stochastic_noise_mode single
          --datasets.vla_data.stochastic_noise_severities low,medium,high) ;;
      stage3_compositional_random)
        args=("${noise_args[@]}" --datasets.vla_data.stochastic_noise_mode compositional
          --datasets.vla_data.stochastic_noise_severities low,medium,high
          --datasets.vla_data.stochastic_tri_modal_probability 0.1) ;;
      stage4_recovery_random)
        args=("${noise_args[@]}" --datasets.vla_data.stochastic_noise_mode compositional
          --datasets.vla_data.stochastic_noise_severities low,medium
          --datasets.vla_data.stochastic_clean_probability 0.9) ;;
    esac
    if [[ -n "$checkpoint" ]]; then
      args+=(--trainer.pretrained_checkpoint "$checkpoint")
    fi
    echo "Training $model_name on $libero_suite: ${stages[i]} (${steps[i]} steps)"
    run_stage "${roots[i]}" "${ids[i]}" "${steps[i]}" "$libero_suite" "${args[@]}"
    checkpoint="${checkpoints[i]}"
  done
done

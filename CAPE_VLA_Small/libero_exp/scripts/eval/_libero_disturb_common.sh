#!/bin/bash

# Stable CPU evaluation defaults.  Hide GPUs from PyTorch, keep CPU BLAS
# libraries from oversubscribing, and stream success logs immediately.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

has_hydra_override() {
    local key=$1
    shift
    local arg
    local normalized
    for arg in "$@"; do
        normalized="${arg#++}"
        normalized="${normalized#+}"
        [[ "${normalized}" == "${key}="* ]] && return 0
    done
    return 1
}

append_eval_case() {
    local label=$1
    local condition=$2
    local severity=$3
    local visual_noise=$4
    local action_noise=$5
    local environment_noise=$6
    EVAL_CASES+=("${label}|${condition}|${severity}|${visual_noise}|${action_noise}|${environment_noise}")
}

append_eval_case_with_severities() {
    local prefix=$1
    local condition=$2
    local visual_noise=$3
    local action_noise=$4
    local environment_noise=$5
    local severity
    for severity in "${ACTIVE_SEVERITIES[@]}"; do
        append_eval_case "${prefix}_${severity}" "${condition}" "${severity}" "${visual_noise}" "${action_noise}" "${environment_noise}"
    done
}

normalize_disturb_category() {
    case "$1" in
        image|visual)
            echo "observation"
            ;;
        environment)
            echo "env"
            ;;
        *)
            echo "$1"
            ;;
    esac
}

set_active_severities() {
    local severity_filter=$1
    case "${severity_filter}" in
        low|all)
            ACTIVE_SEVERITIES=(low)
            ;;
        *)
            echo "Evaluation severity must be low."
            return 1
            ;;
    esac
}

build_eval_cases() {
    local target_set
    target_set="$(normalize_disturb_category "$1")"
    local severity_filter=$2

    set_active_severities "${severity_filter}" || return 1
    EVAL_CASES=()

    case "${target_set}" in
        clean)
            append_eval_case "clean" "clean" "low" "" "" ""
            ;;
        observation)
            append_eval_case_with_severities "observation_blur" "visual_only" "blur" "" ""
            append_eval_case_with_severities "observation_image_shift" "visual_only" "image_shift" "" ""
            append_eval_case_with_severities "observation_rotation" "visual_only" "image_rotation" "" ""
            append_eval_case_with_severities "observation_color_jitter" "visual_only" "enhanced_color_jitter" "" ""
            ;;
        action)
            append_eval_case_with_severities "action_uniform" "action_only" "" "uniform" ""
            append_eval_case_with_severities "action_salt_pepper" "action_only" "" "salt_pepper" ""
            append_eval_case_with_severities "action_gaussian" "action_only" "" "gaussian" ""
            append_eval_case_with_severities "action_impulse" "action_only" "" "impulse" ""
            ;;
        env)
            append_eval_case_with_severities "env_shadow" "env_only" "" "" "shadow"
            append_eval_case_with_severities "env_object_occlusion" "env_only" "" "" "object_occlusion"
            ;;
        unseen)
            append_eval_case_with_severities "unseen_observation_salt_pepper" "visual_only" "salt_pepper" "" ""
            append_eval_case_with_severities "unseen_observation_gaussian" "visual_only" "gaussian" "" ""
            append_eval_case_with_severities "unseen_action_constant" "action_only" "" "constant" ""
            append_eval_case_with_severities "unseen_action_cauchy" "action_only" "" "cauchy" ""
            append_eval_case_with_severities "unseen_env_light_intensity" "env_only" "" "" "light_intensity"
            append_eval_case_with_severities "unseen_env_light_direction" "env_only" "" "" "light_direction"
            append_eval_case_with_severities "unseen_env_random_occlusion" "env_only" "" "" "random_occlusion"
            append_eval_case_with_severities "unseen_env_scratch_stain" "env_only" "" "" "scratch_stain"
            append_eval_case_with_severities "unseen_mixed_observation_blur_action_uniform" "mixed_action_visual" "blur" "uniform" ""
            append_eval_case_with_severities "unseen_mixed_observation_color_jitter_env_random_occlusion" "mixed_visual_environment" "enhanced_color_jitter" "" "random_occlusion"
            append_eval_case_with_severities "unseen_mixed_all_blur_gaussian_light_intensity" "mixed_all" "blur" "gaussian" "light_intensity"
            ;;
        mixed)
            append_eval_case_with_severities "mixed_observation_blur_action_gaussian" "mixed_action_visual" "blur" "gaussian" ""
            append_eval_case_with_severities "mixed_observation_gaussian_action_impulse" "mixed_action_visual" "gaussian" "impulse" ""
            append_eval_case_with_severities "mixed_observation_rotation_env_shadow" "mixed_visual_environment" "image_rotation" "" "shadow"
            append_eval_case_with_severities "mixed_observation_color_jitter_env_object_occlusion" "mixed_visual_environment" "enhanced_color_jitter" "" "object_occlusion"
            append_eval_case_with_severities "mixed_action_uniform_env_shadow" "mixed_action_environment" "" "uniform" "shadow"
            append_eval_case_with_severities "mixed_action_salt_pepper_env_object_occlusion" "mixed_action_environment" "" "salt_pepper" "object_occlusion"
            append_eval_case_with_severities "mixed_all_blur_gaussian_shadow" "mixed_all" "blur" "gaussian" "shadow"
            append_eval_case_with_severities "mixed_all_rotation_impulse_object_occlusion" "mixed_all" "image_rotation" "impulse" "object_occlusion"
            ;;
        single)
            build_eval_cases observation "${severity_filter}" || return 1
            local observation_cases=("${EVAL_CASES[@]}")
            build_eval_cases action "${severity_filter}" || return 1
            local action_cases=("${EVAL_CASES[@]}")
            build_eval_cases env "${severity_filter}" || return 1
            EVAL_CASES=("${observation_cases[@]}" "${action_cases[@]}" "${EVAL_CASES[@]}")
            ;;
        all)
            build_eval_cases single "${severity_filter}" || return 1
            local single_cases=("${EVAL_CASES[@]}")
            build_eval_cases mixed "${severity_filter}" || return 1
            local mixed_cases=("${EVAL_CASES[@]}")
            build_eval_cases unseen "${severity_filter}" || return 1
            EVAL_CASES=("clean|clean|low|||" "${single_cases[@]}" "${mixed_cases[@]}" "${EVAL_CASES[@]}")
            ;;
        *)
            echo "Unknown disturb_category: ${target_set}"
            return 1
            ;;
    esac
}

run_disturbance_eval() {
    local load_path=$1
    local case_root=$2
    local eval_all=$3
    local case_label=$4
    local condition=$5
    local severity=$6
    local visual_noise=$7
    local action_noise=$8
    local environment_noise=$9
    shift 9
    local extra_args=("$@")
    local default_args=()
    local force_cpu_args=()
    local default_parallel_rollouts="${EVAL_PARALLEL_ROLLOUTS:-1}"
    local quiet_eval="${EVAL_QUIET:-True}"

    has_hydra_override "env.num_env_rollouts" "${extra_args[@]}" || default_args+=("env.num_env_rollouts=${default_parallel_rollouts}")
    has_hydra_override "eval.save_video" "${extra_args[@]}" || default_args+=("++eval.save_video=False")
    has_hydra_override "eval.quiet" "${extra_args[@]}" || default_args+=("++eval.quiet=${quiet_eval}")
    has_hydra_override "eval.show_progress" "${extra_args[@]}" || default_args+=("++eval.show_progress=False")
    has_hydra_override "eval.use_subproc_vector_env" "${extra_args[@]}" || default_args+=("++eval.use_subproc_vector_env=False")

    local result_dirname="${case_root}/${case_label}"
    local result_dir="${load_path}/${result_dirname}"
    local hydra_dir="${result_dir}/hydra"
    mkdir -p "${result_dir}"

    if find "${result_dir}" -maxdepth 1 -name 'summary_*.csv' -print -quit | grep -q .; then
        echo "Skip existing evaluation: ${result_dir}"
        return 0
    fi

    python eval_libero.py \
        --config-path="${load_path}" \
        --config-name=config.yaml \
        hydra.run.dir="${hydra_dir}" \
        eval.load_path="${load_path}" \
        eval.eval_all="${eval_all}" \
        ++eval.result_dirname="${result_dirname}" \
        ++eval.noise_condition="${condition}" \
        ++eval.visual_noise="${visual_noise}" \
        ++eval.action_noise="${action_noise}" \
        ++eval.environment_noise="${environment_noise}" \
        "${default_args[@]}" \
        "${extra_args[@]}" \
        ++eval.noise_severity=low \
        data.noise=false \
        "${force_cpu_args[@]}"
}

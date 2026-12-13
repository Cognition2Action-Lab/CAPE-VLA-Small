import json
import dataclasses
import hashlib
import logging
import os
import tempfile
import pathlib
from pathlib import Path

import cv2
import numpy as np
import tqdm
import tyro
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import DummyVectorEnv, OffScreenRenderEnv, SubprocVectorEnv

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from examples.LIBERO.model2libero_interface import M1Inference
from cape_vla.utils.action_noise import apply_action_noise_numpy
from cape_vla.utils.img_noise import (
    apply_robustvla_environment_noise_with_severity,
    apply_robustvla_image_noise_with_severity,
)


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
MODEL_INPUT_RESOLUTION = (224, 224)


def _binarize_gripper_open(open_val: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(open_val, dtype=np.float32).reshape(-1)
    v = float(arr[0])
    bin_val = 1.0 - 2.0 * (v > 0.5)
    return np.asarray([bin_val], dtype=np.float32)


def _raw_action_to_env_action(raw_action_vector: np.ndarray) -> np.ndarray:
    raw_action_vector = np.asarray(raw_action_vector, dtype=np.float32).reshape(-1)
    world_vector_delta = raw_action_vector[:3]
    rotation_delta = raw_action_vector[3:6]
    open_gripper = raw_action_vector[6:7]
    gripper = _binarize_gripper_open(open_gripper)
    if not (world_vector_delta.size == 3 and rotation_delta.size == 3 and open_gripper.size == 1):
        raise ValueError(
            f"Invalid action sizes: world_vector={world_vector_delta.shape}, "
            f"rotation_delta={rotation_delta.shape}, gripper={gripper.shape}"
        )
    return np.concatenate([world_vector_delta, rotation_delta, gripper], axis=0).astype(np.float32)


def _build_disturbance_config(
    condition: str,
    visual_noise: str,
    action_noise: str,
    environment_noise: str,
) -> dict[str, bool | str | None]:
    if condition == "clean":
        return {
            "enable_visual_noise": False,
            "enable_action_noise": False,
            "enable_environment_noise": False,
            "visual_noise_type": None,
            "action_noise_type": None,
            "environment_noise_type": None,
        }
    if condition == "visual_only":
        if not visual_noise:
            raise ValueError("visual_only requires --args.visual-noise")
        return {
            "enable_visual_noise": True,
            "enable_action_noise": False,
            "enable_environment_noise": False,
            "visual_noise_type": visual_noise,
            "action_noise_type": None,
            "environment_noise_type": None,
        }
    if condition == "action_only":
        if not action_noise:
            raise ValueError("action_only requires --args.action-noise")
        return {
            "enable_visual_noise": False,
            "enable_action_noise": True,
            "enable_environment_noise": False,
            "visual_noise_type": None,
            "action_noise_type": action_noise,
            "environment_noise_type": None,
        }
    if condition == "env_only":
        if not environment_noise:
            raise ValueError("env_only requires --args.environment-noise")
        return {
            "enable_visual_noise": False,
            "enable_action_noise": False,
            "enable_environment_noise": True,
            "visual_noise_type": None,
            "action_noise_type": None,
            "environment_noise_type": environment_noise,
        }
    if condition == "mixed_action_visual":
        return {
            "enable_visual_noise": True,
            "enable_action_noise": True,
            "enable_environment_noise": False,
            "visual_noise_type": visual_noise or "blur",
            "action_noise_type": action_noise or "gaussian",
            "environment_noise_type": None,
        }
    if condition == "mixed_action_environment":
        return {
            "enable_visual_noise": False,
            "enable_action_noise": True,
            "enable_environment_noise": True,
            "visual_noise_type": None,
            "action_noise_type": action_noise or "gaussian",
            "environment_noise_type": environment_noise or "shadow",
        }
    if condition == "mixed_visual_environment":
        return {
            "enable_visual_noise": True,
            "enable_action_noise": False,
            "enable_environment_noise": True,
            "visual_noise_type": visual_noise or "blur",
            "action_noise_type": None,
            "environment_noise_type": environment_noise or "shadow",
        }
    if condition == "mixed_all":
        if not visual_noise or not action_noise or not environment_noise:
            raise ValueError("mixed_all requires --args.visual-noise, --args.action-noise, and --args.environment-noise")
        return {
            "enable_visual_noise": True,
            "enable_action_noise": True,
            "enable_environment_noise": True,
            "visual_noise_type": visual_noise,
            "action_noise_type": action_noise,
            "environment_noise_type": environment_noise,
        }
    if condition == "joint":
        if not visual_noise or not action_noise:
            raise ValueError("joint requires both --args.visual-noise and --args.action-noise")
        return {
            "enable_visual_noise": True,
            "enable_action_noise": True,
            "enable_environment_noise": False,
            "visual_noise_type": visual_noise,
            "action_noise_type": action_noise,
            "environment_noise_type": None,
        }
    raise ValueError(f"Unsupported condition: {condition}")


def _stable_seed(*parts: object) -> int:
    payload = "::".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def _apply_visual_noise(image: np.ndarray, noise_type: str | None, severity: str, seed: int) -> np.ndarray:
    if noise_type is None:
        return image
    return apply_robustvla_image_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity=severity,
        seed=seed,
    )


def _apply_environment_noise(image: np.ndarray, noise_type: str | None, severity: str, seed: int) -> np.ndarray:
    if noise_type is None:
        return image
    return apply_robustvla_environment_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity=severity,
        seed=seed,
    )


def _resize_for_model_input(image: np.ndarray, target_size: tuple[int, int] = MODEL_INPUT_RESOLUTION) -> np.ndarray:
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if image.shape[0] == target_h and image.shape[1] == target_w:
        return image
    return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 10093
    resize_size = [224, 224]
    task_suite_name: str = "libero_goal"
    num_steps_wait: int = 10
    num_trials_per_task: int = 50
    seed: int = 7
    unnorm_key: str | None = None
    pretrained_path: str = ""
    log_path: str = "outputs/eval"
    condition: str = "clean"
    visual_noise: str = ""
    action_noise: str = ""
    environment_noise: str = ""
    severity: str = "medium"
    action_noise_mode: str = "training_like"
    num_parallel_envs: int = 8


def eval_libero(args: Args) -> None:
    disturbance = _build_disturbance_config(
        args.condition,
        args.visual_noise,
        args.action_noise,
        args.environment_noise,
    )
    if args.action_noise_mode not in {"execution", "training_like"}:
        raise ValueError(f"Unsupported action_noise_mode: {args.action_noise_mode}")
    logging.info(f"Arguments: {json.dumps(dataclasses.asdict(args), indent=4)}")

    np.random.seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    Path(args.log_path).mkdir(parents=True, exist_ok=True)
    run_id = f"{args.condition}_{args.visual_noise or 'none'}_{args.action_noise or 'none'}_{args.environment_noise or 'none'}_{args.severity}"
    settings = dataclasses.asdict(args)
    settings["pretrained_path"] = str(Path(args.pretrained_path).resolve())
    run_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
    log_file_name = f"{args.log_path}/libero_eval_{args.task_suite_name}_{run_id}_{run_key}.log"
    if os.path.exists(log_file_name):
        print(f"Log file {log_file_name} already exists. Skipping...")
        return
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.log_path, suffix=".partial", delete=False) as log_file:
        log_file.write(f"Task suite: {args.task_suite_name}\n")


        if args.task_suite_name == "libero_spatial":
            max_steps = 220
        elif args.task_suite_name == "libero_object":
            max_steps = 280
        elif args.task_suite_name == "libero_goal":
            max_steps = 300
        elif args.task_suite_name == "libero_10":
            max_steps = 520
        elif args.task_suite_name == "libero_90":
            max_steps = 400
        else:
            raise ValueError(f"Unknown task suite: {args.task_suite_name}")

        model = M1Inference(
            policy_ckpt_path=args.pretrained_path,
            unnorm_key=args.unnorm_key,
            host=args.host,
            port=args.port,
            image_size=args.resize_size,
            direct=True,
        )

        total_episodes, total_successes = 0, 0
        parallel_envs = max(1, min(args.num_parallel_envs, args.num_trials_per_task))
        logging.info(f"Parallel eval envs: {parallel_envs}")

        for task_id in tqdm.tqdm(range(num_tasks_in_suite)):
            task = task_suite.get_task(task_id)
            initial_states = task_suite.get_task_init_states(task_id)
            env, task_description = _get_libero_vector_env(task, LIBERO_ENV_RESOLUTION, args.seed, parallel_envs)

            try:
                task_episodes, task_successes = 0, 0
                for batch_start in tqdm.tqdm(range(0, args.num_trials_per_task, parallel_envs)):
                    batch_size = min(parallel_envs, args.num_trials_per_task - batch_start)
                    valid_mask = np.zeros(parallel_envs, dtype=bool)
                    valid_mask[:batch_size] = True

                    episode_indices = np.full(parallel_envs, batch_start, dtype=np.int64)
                    episode_indices[:batch_size] = np.arange(batch_start, batch_start + batch_size, dtype=np.int64)
                    init_states_batch = _stack_init_states(initial_states, episode_indices)

                    logging.info(f"\nTask: {task_description}")
                    log_file.write(f"\nTask: {task_description}\n")

                    model.reset(task_description=task_description)
                    env.reset()
                    obs = env.set_init_state(init_states_batch)

                    dummy_actions = np.tile(np.asarray(LIBERO_DUMMY_ACTION, dtype=np.float32), (parallel_envs, 1))
                    for _ in range(args.num_steps_wait):
                        obs, _, _, _ = env.step(dummy_actions)


                    dones = ~valid_mask.copy()
                    success_mask = np.zeros(parallel_envs, dtype=bool)

                    for step in range(max_steps):
                        active_indices = np.flatnonzero(valid_mask & ~dones)
                        if active_indices.size == 0:
                            break

                        batch_images = []
                        action_seeds = [None] * parallel_envs
                        for env_idx in range(parallel_envs):
                            env_obs = obs[env_idx]
                            img = _resize_for_model_input(np.ascontiguousarray(env_obs["agentview_image"][::-1, ::-1]))
                            wrist_img = _resize_for_model_input(
                                np.ascontiguousarray(env_obs["robot0_eye_in_hand_image"][::-1, ::-1])
                            )

                            frame_idx = step + 1
                            episode_idx = int(episode_indices[env_idx])
                            visual_seed = _stable_seed(
                                "visual", args.task_suite_name, task_id, episode_idx, frame_idx, args.severity
                            )
                            action_seed = _stable_seed(
                                "action", args.task_suite_name, task_id, episode_idx, frame_idx, args.severity
                            )
                            action_seeds[env_idx] = action_seed
                            env_seed = _stable_seed(
                                "environment", args.task_suite_name, task_id, episode_idx, frame_idx, args.severity
                            )

                            if disturbance["enable_visual_noise"]:
                                img = _apply_visual_noise(
                                    img,
                                    disturbance["visual_noise_type"],
                                    args.severity,
                                    _stable_seed("visual", "primary", visual_seed),
                                )
                                wrist_img = _apply_visual_noise(
                                    wrist_img,
                                    disturbance["visual_noise_type"],
                                    args.severity,
                                    _stable_seed("visual", "wrist", visual_seed),
                                )

                            if disturbance["enable_environment_noise"]:
                                img = _apply_environment_noise(
                                    img,
                                    disturbance["environment_noise_type"],
                                    args.severity,
                                    _stable_seed("environment", "primary", env_seed),
                                )
                                wrist_img = _apply_environment_noise(
                                    wrist_img,
                                    disturbance["environment_noise_type"],
                                    args.severity,
                                    _stable_seed("environment", "wrist", env_seed),
                                )

                            batch_images.append([img, wrist_img])

                        response = model.batch_step(
                            batch_images=batch_images,
                            task_descriptions=[task_description] * len(batch_images),
                            step=step,
                        )

                        raw_action_vectors = np.asarray(response["raw_action_vectors"], dtype=np.float32)
                        normalized_action_vectors = np.asarray(response["normalized_action_vectors"], dtype=np.float32)
                        env_actions = dummy_actions.copy()

                        for env_idx in active_indices:
                            raw_action_vector = raw_action_vectors[env_idx].reshape(-1)
                            normalized_action_vector = normalized_action_vectors[env_idx].reshape(-1)
                            pre_noise_action = _raw_action_to_env_action(raw_action_vector)
                            delta_action = pre_noise_action.copy()
                            if disturbance["enable_action_noise"]:
                                action_seed = int(action_seeds[env_idx])
                                if args.action_noise_mode == "training_like":


                                    noisy_normalized_action = apply_action_noise_numpy(
                                        normalized_action_vector,
                                        noise_type=str(disturbance["action_noise_type"]),
                                        severity=args.severity,
                                        seed=action_seed,
                                    )
                                    noisy_raw_action = M1Inference.unnormalize_actions(
                                        noisy_normalized_action.reshape(1, -1).copy(),
                                        model.action_norm_stats,
                                    ).reshape(-1)
                                    delta_action = _raw_action_to_env_action(noisy_raw_action)
                                else:
                                    delta_action = apply_action_noise_numpy(
                                        delta_action,
                                        noise_type=str(disturbance["action_noise_type"]),
                                        severity=args.severity,
                                        seed=action_seed,
                                    )

                            env_actions[env_idx] = delta_action.astype(np.float32)

                        obs, _, done_batch, _ = env.step(env_actions)
                        for env_idx in active_indices:
                            if bool(done_batch[env_idx]):
                                dones[env_idx] = True
                                success_mask[env_idx] = True

                    for env_slot in range(batch_size):
                        episode_idx = int(episode_indices[env_slot])
                        episode_success = bool(success_mask[env_slot])
                        if episode_success:
                            task_successes += 1
                            total_successes += 1
                        task_episodes += 1
                        total_episodes += 1


                        logging.info(f"Success: {episode_success}")
                        logging.info(f"# episodes completed so far: {total_episodes}")
                        logging.info(
                            f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)"
                        )
                        log_file.write(f"Success: {episode_success}\n")
                        log_file.write(f"# episodes completed so far: {total_episodes}\n")
                        log_file.write(
                            f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)\n"
                        )
                        log_file.flush()

                logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
                logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")
                log_file.write(f"Current task success rate: {float(task_successes) / float(task_episodes)}\n")
                log_file.write(f"Current total success rate: {float(total_successes) / float(total_episodes)}\n")
                log_file.flush()
            finally:
                env.close()


        logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
        logging.info(f"Total episodes: {total_episodes}")
        log_file.write(f"Total success rate: {total_successes / total_episodes:.4f}\nTotal episodes: {total_episodes}\n")
    os.replace(log_file.name, log_file_name)


def _stack_init_states(initial_states, episode_indices: np.ndarray) -> np.ndarray:
    return np.stack([np.asarray(initial_states[int(idx)]) for idx in episode_indices], axis=0)


def _get_libero_vector_env(task, resolution, seed, env_num):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }

    env_fns = [lambda env_args=env_args: OffScreenRenderEnv(**env_args) for _ in range(env_num)]
    env = DummyVectorEnv(env_fns) if env_num == 1 else SubprocVectorEnv(env_fns)
    env.seed(seed)
    return env, task_description


if __name__ == "__main__":
    tyro.cli(eval_libero)

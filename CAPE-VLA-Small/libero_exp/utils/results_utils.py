import os
import pickle
import logging
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List
from einops import rearrange
import cv2
from .data_utils import raw_obs_to_tensor_obs
from .video_utils import video_pad_time, rearrange_videos, render_done_to_boundary
from .action_noise import apply_action_noise_numpy
from .eval_noise import (
    apply_eval_environment_noise,
    apply_eval_visual_noise,
    apply_image_perturbation as apply_reference_image_perturbation,
    build_disturbance_config,
    stable_seed,
)

# 定义需要保存的关键状态
essential_keys = [
    'robot0_eef_pos',      # 末端位置
    'robot0_eef_quat',     # 末端姿态（可选）
    'robot0_joint_pos',    # 关节位置
    'robot0_joint_vel',    # 关节速度
    'robot0_gripper_qpos', # 夹爪位置
    'robot0_gripper_qvel', # 夹爪速度
]

@torch.no_grad()
def rollout(cfg, env_dict, policy, env_num, num_env_rollouts, horizon=None, return_wandb_video=False,
            success_vid_first=False, fail_vid_first=False, video_writer=None, device=None,
            total_rollouts=None):
    """Run policy rollouts.

    ``env_num`` is the number of rollout batches and ``num_env_rollouts`` is the
    number of vectorized environments in each batch.  ``total_rollouts`` can be
    used to keep the exact number of requested episodes when the last batch is
    only partially filled.

    Video tensors are expensive (often GBs per eval).  They are now returned only
    when ``return_wandb_video=True``; ``video_writer`` can still save videos to
    disk without keeping all frames in memory.
    """
    policy.eval()
    collect_videos = bool(return_wandb_video)
    quiet = bool(cfg.eval.get("quiet", False))
    show_progress = bool(cfg.eval.get("show_progress", not quiet))
    total_rollouts = env_num * num_env_rollouts if total_rollouts is None else int(total_rollouts)
    all_env_indices = []
    all_task_indices = []
    all_env_succ = []
    all_env_horizon = []
    env_vid = []
    all_env_descriptions = []
    all_traj_paths = []   # 存储每个环境轨迹目录

    # 获取时间步长（dt），用于后续计算加速度/加加速度
    try:
        first_env = next(iter(env_dict.values()))[2]
        dt = first_env.env._control_timestep
    except (AttributeError, IndexError):
        dt = 0.05
        logging.warning(f"Using default dt={dt}")

    disturbance = build_disturbance_config(
        cfg.eval.get("noise_condition", "clean"),
        cfg.eval.get("visual_noise", ""),
        cfg.eval.get("action_noise", ""),
        cfg.eval.get("environment_noise", ""),
    )
    noise_severity = str(cfg.eval.get("noise_severity", "medium"))

    for env_description, (env_idx, task_idx, env, init_states, task_emb) in env_dict.items():
        all_env_indices.append(env_idx)
        all_task_indices.append(task_idx)
        all_succ = []
        all_horizon = []
        vid = []

        # 创建保存该环境轨迹数据的目录
        traj_save_dir = os.path.join(cfg.eval.load_path, 'eval_results', 'trajectory_data', f'env{env_idx}_task{task_idx}')
        os.makedirs(traj_save_dir, exist_ok=True)
        all_traj_paths.append(traj_save_dir)

        if video_writer is not None:
            final_video_path = os.path.join(video_writer.video_path,
                                            str(task_idx) + '.' + env_description.split('/')[-1])
            if os.path.exists(final_video_path):
                files = os.listdir(final_video_path)
                if files != []:
                    success_files = [file for file in files if file.endswith("True.mp4")]
                    all_succ += [len(success_files) / num_env_rollouts]
                    all_horizon += [0]
                    if collect_videos:
                        vid += [0]

                    all_env_succ.append(np.array(all_succ).astype(np.float32))
                    all_env_horizon.append(all_horizon)
                    env_vid.append(vid)
                    logging.info(f"***{task_idx} {env_description.split('/')[-1]}*** has done!!!")
                    continue

        for env_num_i in range(env_num):
            rollout_start = env_num_i * num_env_rollouts
            current_num_rollouts = min(num_env_rollouts, total_rollouts - rollout_start)
            if current_num_rollouts <= 0:
                break
            active_env_ids = list(range(current_num_rollouts))

            # CPU / DummyVectorEnv evaluation needs a real reset before
            # set_init_state(); otherwise LIBERO keeps the terminated flag from
            # the previous episode and the next env.step() raises
            # "executing action in terminated episode".  For the unstable
            # SubprocVectorEnv path we still skip reset to avoid worker EOFs.
            if not bool(cfg.eval.get("use_subproc_vector_env", False)):
                env.reset()
                env.seed(cfg.train.seed)
            policy.reset()
            if video_writer is not None:
                video_writer.reset()
            init_state_batch = init_states[rollout_start: rollout_start + current_num_rollouts]
            obs = env.set_init_state(
                init_state_batch,
                id=active_env_ids if current_num_rollouts != getattr(env, "env_num", current_num_rollouts) else None,
            )
            if cfg.policy.policy_head.network == "DPHead":
                action_dim = cfg.policy.policy_head.network_kwargs.in_channels
            else:
                action_dim = cfg.policy.policy_head.network_kwargs.output_size

            dummy_actions = np.zeros((current_num_rollouts, action_dim))
            for _ in range(5):
                env.step(
                    dummy_actions,
                    id=active_env_ids if current_num_rollouts != getattr(env, "env_num", current_num_rollouts) else None,
                )

            dones = [False] * current_num_rollouts
            num_success = 0
            episode_frames = []
            episode_states = []    # 每个元素为字典（只包含 essential_keys）
            episode_actions = []   # 每个元素为动作数组
            agentview_noise_history = [[] for _ in range(current_num_rollouts)]
            eye_in_hand_noise_history = [[] for _ in range(current_num_rollouts)]

            step_iter = tqdm(range(horizon), leave=False) if show_progress else range(horizon)
            step_i = -1
            for step_i in step_iter:
                if cfg.data.noise:
                    if not quiet:
                        logging.info("Adding noise to images...")
                    img_agentview = obs[0]["agentview_image"]
                    img_eye_in_hand = obs[0]["robot0_eye_in_hand_image"]

                    img_agentview = cv2.cvtColor(img_agentview, cv2.COLOR_BGR2RGB)
                    img_eye_in_hand = cv2.cvtColor(img_eye_in_hand, cv2.COLOR_BGR2RGB)
                    past_img_agentview_list = [img_agentview.copy()]
                    past_img_eye_in_hand_list = [img_eye_in_hand.copy()]

                    img_agentview = apply_reference_image_perturbation(
                        image=img_agentview,
                        category=cfg.data.category,
                        ptype=cfg.data.ptype,
                        variant=cfg.data.variant,
                        seed=cfg.train.seed,
                        past_image_list=past_img_agentview_list,
                    )
                    img_eye_in_hand = apply_reference_image_perturbation(
                        image=img_eye_in_hand,
                        category=cfg.data.category,
                        ptype=cfg.data.ptype,
                        variant=cfg.data.variant,
                        seed=cfg.train.seed,
                        past_image_list=past_img_eye_in_hand_list,
                    )

                    obs[0]["agentview_image"] = img_agentview
                    obs[0]["robot0_eye_in_hand_image"] = img_eye_in_hand

                if disturbance["enable_visual_noise"] or disturbance["enable_environment_noise"]:
                    frame_idx = step_i + 1
                    for env_slot in range(current_num_rollouts):
                        img_agentview = np.ascontiguousarray(obs[env_slot]["agentview_image"])
                        img_eye_in_hand = np.ascontiguousarray(obs[env_slot]["robot0_eye_in_hand_image"])

                        episode_idx = int(rollout_start + env_slot)
                        visual_seed = stable_seed(
                            "visual",
                            cfg.data.env_name,
                            env_idx,
                            task_idx,
                            episode_idx,
                            frame_idx,
                            noise_severity,
                            cfg.eval.get("noise_condition", "clean"),
                        )
                        environment_seed = stable_seed(
                            "environment",
                            cfg.data.env_name,
                            env_idx,
                            task_idx,
                            episode_idx,
                            frame_idx,
                            noise_severity,
                            cfg.eval.get("noise_condition", "clean"),
                        )

                        if disturbance["enable_visual_noise"]:
                            img_agentview = apply_eval_visual_noise(
                                img_agentview,
                                disturbance["visual_noise_type"],
                                severity=noise_severity,
                                seed=stable_seed("visual", "primary", visual_seed),
                                past_image_list=agentview_noise_history[env_slot] if agentview_noise_history[env_slot] else [img_agentview],
                            )
                            img_eye_in_hand = apply_eval_visual_noise(
                                img_eye_in_hand,
                                disturbance["visual_noise_type"],
                                severity=noise_severity,
                                seed=stable_seed("visual", "wrist", visual_seed),
                                past_image_list=eye_in_hand_noise_history[env_slot] if eye_in_hand_noise_history[env_slot] else [img_eye_in_hand],
                            )

                        if disturbance["enable_environment_noise"]:
                            img_agentview = apply_eval_environment_noise(
                                img_agentview,
                                disturbance["environment_noise_type"],
                                severity=noise_severity,
                                seed=stable_seed("environment", "primary", environment_seed),
                            )
                            img_eye_in_hand = apply_eval_environment_noise(
                                img_eye_in_hand,
                                disturbance["environment_noise_type"],
                                severity=noise_severity,
                                seed=stable_seed("environment", "wrist", environment_seed),
                            )

                        obs[env_slot]["agentview_image"] = img_agentview
                        obs[env_slot]["robot0_eye_in_hand_image"] = img_eye_in_hand
                        agentview_noise_history[env_slot].append(img_agentview.copy())
                        eye_in_hand_noise_history[env_slot].append(img_eye_in_hand.copy())

                data = raw_obs_to_tensor_obs(obs, task_emb, cfg, device)

                if cfg.policy.policy_head.network == "DPHead":
                    a = np.asarray(policy.get_action(cfg, data))
                    if a.ndim == 1:
                        a = a.reshape(1, action_dim)
                    else:
                        a = a.reshape(current_num_rollouts, action_dim)
                else:
                    a = policy.get_action(cfg, data)

                if disturbance["enable_action_noise"]:
                    action_array = np.asarray(a)
                    if action_array.ndim == 1:
                        action_array = action_array[None, :]
                    noisy_actions = []
                    for env_slot, action_row in enumerate(action_array):
                        action_seed = stable_seed(
                            "action",
                            cfg.data.env_name,
                            env_idx,
                            task_idx,
                            rollout_start // max(1, num_env_rollouts),
                            env_slot,
                            step_i + 1,
                            noise_severity,
                            cfg.eval.get("noise_condition", "clean"),
                        )
                        # Current policies emit the final action tensor already aligned with
                        # training labels, so both evaluation modes perturb the same space.
                        noisy_row = apply_action_noise_numpy(
                            action_row,
                            noise_type=str(disturbance["action_noise_type"]),
                            severity=noise_severity,
                            seed=action_seed,
                        )
                        noisy_actions.append(noisy_row)
                    a = np.stack(noisy_actions, axis=0).astype(action_array.dtype, copy=False)

                episode_actions.append(np.array(a).copy())

                # 保存关键状态（从 obs[0] 提取）
                state_dict = {}
                for key in essential_keys:
                    if key in obs[0]:
                        val = obs[0][key]
                        if isinstance(val, np.ndarray):
                            state_dict[key] = val.copy()
                        else:
                            state_dict[key] = val
                episode_states.append(state_dict)

                obs, r, done, info = env.step(
                    a,
                    id=active_env_ids if current_num_rollouts != getattr(env, "env_num", current_num_rollouts) else None,
                )
                # episode_eef_pos.append(np.asarray(obs[0]["robot0_eef_pos"], dtype=np.float32))
                # print("episode_eef_pos: ", episode_eef_pos)

                if collect_videos:
                    video_img = []
                for k in range(current_num_rollouts):
                    dones[k] = dones[k] or done[k]
                    if collect_videos:
                        video_img.append(obs[k]["agentview_image"][::-1])
                if collect_videos:
                    video_img = np.stack(video_img, axis=0)
                    frame = rearrange(video_img, "b h w c -> b c h w")
                    frame = render_done_to_boundary(frame, dones)
                    episode_frames.append(frame)

                if video_writer is not None:
                    video_writer.append_vector_obs(obs, dones, camera_name="agentview_image")

                if all(dones):
                    break

            if video_writer is not None:
                video_writer.get_last_info(env_num_i, dones, env_description, task_idx)
                video_writer.save()

            for k in range(current_num_rollouts):
                episode_success = bool(dones[k])
                num_success += int(episode_success)
                all_succ += [int(episode_success)]
                all_horizon += [step_i + 1]
                completed = len(all_succ)
                rate = float(np.mean(all_succ)) if completed else 0.0
                logging.info(
                    f"Success: {episode_success} "
                    f"(task={task_idx}, episode={rollout_start + k + 1}/{total_rollouts}, "
                    f"# successes: {int(np.sum(all_succ))}/{completed}, rate={rate * 100:.1f}%)",
                )

            # # 保存 episode 数据到文件
            # episode_data = {
            #     'states': episode_states,
            #     'actions': episode_actions,
            #     'success': dones[0],            # 单环境，取第一个
            #     'horizon': step_i + 1,
            #     'env_idx': env_idx,
            #     'task_idx': task_idx,
            #     'env_description': env_description,
            #     'rollout_idx': env_num_i,
            #     'dt': dt,
            # }
            # filename = f'rollout_{env_num_i}.pkl'
            # with open(os.path.join(traj_save_dir, filename), 'wb') as f:
            #     pickle.dump(episode_data, f)

            if collect_videos and episode_frames:
                episode_videos = np.stack(episode_frames, axis=1)  # (b, t, c, h, w)
                vid.extend(list(episode_videos))  # b*[(t, c, h, w)]

        if collect_videos and vid:
            vid = video_pad_time(vid)  # (b, t, c, h, w)
            vid, rearrange_idx = rearrange_videos(vid, all_succ, success_vid_first, fail_vid_first)
            all_succ = np.array(all_succ)[rearrange_idx].astype(np.float32)
        else:
            all_succ = np.array(all_succ).astype(np.float32)
        all_env_succ.append(all_succ)
        all_env_horizon.append(all_horizon)
        if collect_videos:
            env_vid.append(video_pad_time(vid) if vid else [])  # [(b, t, c, h, w)]
        all_env_descriptions.append(env_description)
        if len(all_succ) > 0:
            logging.info(f"Current task success rate: {float(np.mean(all_succ))}")

    results = {}
    for idx, (env_idx, task_idx) in enumerate(zip(all_env_indices, all_task_indices)):
        results[f"rollout/horizon_env{env_idx}_task{task_idx}"] = np.mean(all_env_horizon[idx])
        results[f"rollout/success_env{env_idx}_task{task_idx}"] = np.mean(all_env_succ[idx])
        # 可选：将轨迹数据保存路径加入结果，便于后续分析
        results[f"rollout/traj_path_env{env_idx}_task{task_idx}"] = all_traj_paths[idx]
        if collect_videos:
            # 视频直接返回 numpy 数组，不包装为 wandb.Video
            results[f"rollout/vis_env{env_idx}_task{task_idx}"] = env_vid[idx]

    return results


def merge_results(results: List[dict], compute_avg=True):
    merged_results = {}
    for result_dict in results:
        for k, v in result_dict.items():
            if k in merged_results:
                if isinstance(v, list):
                    merged_results[k].append(v)
                else:
                    merged_results[k] = [merged_results[k], v]
            else:
                merged_results[k] = v

    if compute_avg:
        merged_results["rollout/horizon_env_avg"] = np.mean(
            np.array([v for k, v in merged_results.items() if "rollout/horizon_env" in k]).flatten())
        merged_results["rollout/success_env_avg"] = np.mean(
            np.array([v for k, v in merged_results.items() if "rollout/success_env" in k]).flatten())

    return merged_results


def save_success_rate(epoch, success_metrics, summary_file_path):
    # 过滤掉视频键（避免存储大数组）
    metrics_to_save = {k: v for k, v in success_metrics.items() if not k.startswith("rollout/vis_env")}
    metrics_to_save = {k.replace("rollout/", ""): v for k, v in metrics_to_save.items()}
    success_heads = list(metrics_to_save.keys())
    if "success_env_avg" in success_heads:
        success_heads.remove("success_env_avg")
    success_heads = sorted(success_heads, key=lambda x: int(x.split("success_env")[-1].split('task')[-1]) if "success_env" in x else 0)
    success_heads.append("success_env_avg")
    success_heads = ["epoch"] + success_heads

    metrics_to_save["epoch"] = str(epoch)
    df = pd.DataFrame(metrics_to_save, index=[0])

    if os.path.exists(summary_file_path):
        old_summary = pd.read_csv(summary_file_path)
        df = pd.concat([df, old_summary], ignore_index=True)

    df = df[success_heads]
    df.to_csv(summary_file_path)

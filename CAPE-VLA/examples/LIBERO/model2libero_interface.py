from collections import deque
from typing import Optional, Sequence
import os
import cv2 as cv
import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

from examples.SimplerEnv.adaptive_ensemble import AdaptiveEnsembler
from typing import Dict
import numpy as np
from pathlib import Path
from PIL import Image

from cape_vla.model.tools import read_mode_config


class M1Inference:
    def __init__(
        self,
        policy_ckpt_path,
        unnorm_key: Optional[str] = None,
        policy_setup: str = "franka",
        horizon: int = 0,
        action_ensemble = True,
        action_ensemble_horizon: Optional[int] = 3,
        image_size: list[int] = [224, 224],
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        adaptive_ensemble_alpha = 0.1,
        host="0.0.0.0",
        port=10095,
        use_bf16=False,
        direct=False,
    ) -> None:
        

        self.direct = direct
        if self.direct:
            import torch
            from cape_vla.model.framework.base_framework import baseframework
            vla = baseframework.from_pretrained(policy_ckpt_path)
            if use_bf16:
                vla = vla.to(torch.bfloat16)
            self.vla = vla.to("cuda").eval()
        else:
            self.client = WebsocketClientPolicy(host, port)

        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")
        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.image_size = image_size
        self.horizon = horizon
        self.action_ensemble = action_ensemble
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha
        self.action_ensemble_horizon = action_ensemble_horizon
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.task_description = None
        self.image_history = deque(maxlen=self.horizon)
        if self.action_ensemble:
            self.action_ensembler = AdaptiveEnsembler(self.action_ensemble_horizon, self.adaptive_ensemble_alpha)
        else:
            self.action_ensembler = None
        self.num_image_history = 0

        self.action_norm_stats = self.get_action_stats(self.unnorm_key, policy_ckpt_path=policy_ckpt_path)
        self.action_chunk_size = self.get_action_chunk_size(policy_ckpt_path=policy_ckpt_path)
        self.normalized_actions = None
        self.raw_actions = None

    def _add_image_to_history(self, image: np.ndarray) -> None:
        self.image_history.append(image)
        self.num_image_history = min(self.num_image_history + 1, self.horizon)

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.image_history.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.num_image_history = 0

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

    def step(
        self, 
        images, 
        task_description: Optional[str] = None,
        step: int = 0,
        **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Perform one step of inference
        :param image: Input image in the format (H, W, 3), type uint8
        :param task_description: Task description text
        :return: (raw action, processed action)
        """
        batch_response = self.batch_step(
            batch_images=[images],
            task_descriptions=[task_description] if task_description is not None else None,
            step=step,
        )
        raw_actions = batch_response["raw_action_vectors"][:1]
        normalized_action = batch_response["normalized_action_vectors"][:1]

        raw_action = {
            "world_vector": np.array(raw_actions[0, :3]),
            "rotation_delta": np.array(raw_actions[0, 3:6]),
            "open_gripper": np.array(raw_actions[0, 6:7]),
        }

        return {
            "raw_action": raw_action,
            "raw_action_vector": np.array(raw_actions[0], dtype=np.float32),
            "normalized_action_vector": np.array(normalized_action[0], dtype=np.float32),
        }

    def batch_step(
        self,
        batch_images,
        task_descriptions: Optional[list[str]] = None,
        step: int = 0,
        **kwargs,
    ) -> dict[str, np.ndarray | list[dict[str, np.ndarray]]]:
        """Run batched chunked inference for multiple parallel rollout environments."""
        if len(batch_images) == 0:
            raise ValueError("batch_images must not be empty")

        if task_descriptions is None:
            if self.task_description is None:
                raise ValueError("task_descriptions must be provided before the first batch_step call")
            task_descriptions = [self.task_description] * len(batch_images)
        elif len(task_descriptions) != len(batch_images):
            raise ValueError("task_descriptions and batch_images must have the same batch size")
        elif any(desc != task_descriptions[0] for desc in task_descriptions):
            raise ValueError("batch_step currently expects a single shared task description per batch")

        task_description = task_descriptions[0]
        if task_description != self.task_description:
            self.reset(task_description)

        resized_batch_images = [
            [self._resize_image(image) for image in images]
            for images in batch_images
        ]

        vla_input = {
            "batch_images": resized_batch_images,
            "instructions": task_descriptions,
            "unnorm_key": self.unnorm_key,
            "do_sample": False,
            "use_ddim": self.use_ddim,
            "num_ddim_steps": self.num_ddim_steps,
        }

        action_chunk_size = self.action_chunk_size
        chunk_offset = step % action_chunk_size
        if chunk_offset == 0 or self.normalized_actions is None or self.raw_actions is None:
            if self.direct:
                views = [[Image.fromarray(image) for image in sample] for sample in resized_batch_images]
                response = self.vla.predict_action(views, task_descriptions)
                normalized_actions = response["normalized_actions"]
            else:
                response = self.client.infer(vla_input)
                normalized_actions = response["data"]["normalized_actions"]

            self.normalized_actions = np.asarray(normalized_actions, dtype=np.float32).copy()
            self.raw_actions = self._unnormalize_action_batch(
                normalized_actions=self.normalized_actions,
                action_norm_stats=self.action_norm_stats,
            )

        raw_actions = self.raw_actions[:, chunk_offset, :]
        normalized_action = self.normalized_actions[:, chunk_offset, :]
        raw_action_list = [
            {
                "world_vector": np.array(action[:3], dtype=np.float32),
                "rotation_delta": np.array(action[3:6], dtype=np.float32),
                "open_gripper": np.array(action[6:7], dtype=np.float32),
            }
            for action in raw_actions
        ]

        return {
            "raw_action_list": raw_action_list,
            "raw_action_vectors": np.asarray(raw_actions, dtype=np.float32),
            "normalized_action_vectors": np.asarray(normalized_action, dtype=np.float32),
        }

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["max"]), np.array(action_norm_stats["min"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1) 
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )
        
        return actions

    @classmethod
    def _unnormalize_action_batch(
        cls,
        normalized_actions: np.ndarray,
        action_norm_stats: Dict[str, np.ndarray],
    ) -> np.ndarray:
        return np.stack(
            [
                cls.unnormalize_actions(action_chunk, action_norm_stats)
                for action_chunk in normalized_actions
            ],
            axis=0,
        )

    @staticmethod
    def get_action_stats(unnorm_key: str, policy_ckpt_path) -> dict:
        policy_ckpt_path = Path(policy_ckpt_path)
        model_config, norm_stats = read_mode_config(policy_ckpt_path)

        unnorm_key = M1Inference._check_unnorm_key(norm_stats, unnorm_key)
        return norm_stats[unnorm_key]["action"]

    @staticmethod
    def get_action_chunk_size(policy_ckpt_path):
        model_config, _ = read_mode_config(policy_ckpt_path)
        return model_config['framework']['action_model']['future_action_window_size'] + 1

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        if image.shape[0] == int(self.image_size[0]) and image.shape[1] == int(self.image_size[1]):
            return image
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        """
        See primary _check_unnorm_key above.
        """
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key
    

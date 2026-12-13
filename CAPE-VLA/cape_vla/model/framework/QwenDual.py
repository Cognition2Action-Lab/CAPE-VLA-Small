# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025]. 

"""
Qwen-Dual Framework
A lightweight implementation that Qwen2.5-vl + dinov2 + Flow-matching head to directly predict continuous actions
Flow-matching header is copyright from GR00T N1.5
"""
from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

from cape_vla.model.modules.dino_model.dino import get_dino_model
from cape_vla.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


IGNORE_INDEX = -100

from cape_vla.model.framework.base_framework import baseframework
from cape_vla.model.modules.vlm import get_vlm_model
from cape_vla.model.modules.action_model.GR00T_ActionHeader import get_action_model, FlowmatchingActionHead
from cape_vla.training.trainer_utils.trainer_tools import resize_images
from cape_vla.model.tools import FRAMEWORK_REGISTRY
@FRAMEWORK_REGISTRY.register("Qwen-Dual")
class Qwen_Dual(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - Qwen2.5 VL interface for fused language/vision token embeddings
      - Layer-wise QFormer for multi-layer feature aggregation
      - DINO encoder for dense multi-view spatial tokens
      - DiT diffusion head for future action sequence modeling

    Focus: Predict future continuous actions conditioned on images + instruction.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
        **kwargs,
    ) -> None:
        """
        Construct all submodules and cache key configuration values.

        Args:
            config: Hierarchical configuration (OmegaConf/dict) containing framework + trainer sections.
            **kwargs: Reserved for future overrides (unused).
        """
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)

        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = self.qwen_vl_interface.model.config.hidden_size

        self.action_model: FlowmatchingActionHead = get_action_model(config=self.config)

        self.dino_encoder = get_dino_model(
            backone_name=getattr(self.config.framework.dino, "dino_backbone", "dinov2_vits14")
        )
        self.dino_pro = nn.Linear(
            in_features=self.dino_encoder.num_channels, out_features=self.qwen_vl_interface.model.config.hidden_size
        )

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

    def forward(
        self,
        examples: List[dict] = None,
        **kwargs,
    ) -> Tuple:
        """
        Training forward pass: directly regress future actions (no diffusion).

        Flow:
          1. Build QwenVL inputs (images + instruction tokens)
          2. Extract hidden states from configured layer range
          7. Predict action and compute L1 loss

        Args:
            examples: List[dict], each dict requires:
                - image: List[PIL.Image] (multi-view)
                - lang: str instruction
                - action: np.ndarray or list shaped [T, action_dim]
            **kwargs: Reserved.

        Returns:
            dict:
                action_loss (torch.Tensor): Scalar diffusion noise prediction loss.
        """
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        output_action_noise_enabled = [bool(example.get("output_action_noise_enabled", False)) for example in examples]
        output_action_noise_types = [example.get("output_action_noise_type") for example in examples]
        output_action_noise_severities = [example.get("output_action_noise_severity", "medium") for example in examples]
        output_action_noise_seeds = [example.get("output_action_noise_seed") for example in examples]

        state = [example["state"] for example in examples] if "state" in examples[0] else None
        

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            last_hidden = qwenvl_outputs.hidden_states[-1]
            

            image_tensors = self.dino_encoder.prepare_dino_input(batch_images)
            B = len(batch_images)
            dino_features = self.dino_encoder(image_tensors)
            dino_encoded_features = dino_features.reshape(B, -1, dino_features.shape[-1])
            dino_encoded_features = self.dino_pro(dino_encoded_features)


            last_hidden = torch.cat([last_hidden, dino_encoded_features], dim=1)
            

        with torch.autocast("cuda", dtype=torch.float32):
            actions = torch.tensor(
                np.array(actions), device=last_hidden.device, dtype=last_hidden.dtype
            )
            actions_target = actions[:, -(self.future_action_window_size+1):, :]

            repeated_diffusion_steps = (
                self.config.trainer.get("repeated_diffusion_steps", 4) if self.config and self.config.trainer else 4
            )
            actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
            last_hidden_repeated = last_hidden.repeat(repeated_diffusion_steps, 1, 1)
            output_action_noise_enabled_repeated = output_action_noise_enabled * repeated_diffusion_steps
            output_action_noise_types_repeated = output_action_noise_types * repeated_diffusion_steps
            output_action_noise_severities_repeated = output_action_noise_severities * repeated_diffusion_steps
            output_action_noise_seeds_repeated = output_action_noise_seeds * repeated_diffusion_steps
            
            state_repeated = None
            if state is not None:
                state = torch.tensor(np.array(state), device=last_hidden.device, dtype=last_hidden.dtype)
                state_repeated = state.repeat(repeated_diffusion_steps, 1, 1)

            output_dict = self.action_model(
                last_hidden_repeated,
                actions_target_repeated,
                state_repeated,
                output_action_noise_enabled=output_action_noise_enabled_repeated,
                output_action_noise_types=output_action_noise_types_repeated,
                output_action_noise_severities=output_action_noise_severities_repeated,
                output_action_noise_seeds=output_action_noise_seeds_repeated,
            )

        return output_dict

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: List[List[Image.Image]],
        instructions: List[str],
        state: Optional[np.ndarray] = None,
        **kwargs: str,
    ) -> np.ndarray:
        """
        Inference: a single forward pass directly regresses future actions (without diffusion sampling).。

        Steps:
          1. Resize images to training resolution (if specified)
          2. Encode with QwenVL (hidden states retained)
          6. Return normalized action trajectory

        Args:
            batch_images: List of samples; each sample is List[PIL.Image] (multi-view).
            instructions: List[str] natural language task instructions.
            cfg_scale: >1 enables classifier-free guidance (scales conditional vs unconditional).
            use_ddim: Whether to use DDIM deterministic sampling.
            num_ddim_steps: Number of DDIM steps if enabled.
            **kwargs: Reserved.

        Returns:
            dict:
                normalized_actions (np.ndarray): Shape [B, T, action_dim], diffusion-sampled normalized actions.
        """
        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)
    

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )

            last_hidden = qwenvl_outputs.hidden_states[-1]
            

            image_tensors = self.dino_encoder.prepare_dino_input(batch_images)
            B = len(batch_images)
            dino_features = self.dino_encoder(image_tensors)
            dino_encoded_features = dino_features.reshape(B, -1, dino_features.shape[-1])
            dino_encoded_features = self.dino_pro(dino_encoded_features)


            last_hidden = torch.cat([last_hidden, dino_encoded_features], dim=1)
            
        state = torch.from_numpy(np.array(state)).to(last_hidden.device, dtype=last_hidden.dtype) if state is not None else None
        

        with torch.autocast("cuda", dtype=torch.float32):
            pred_actions = self.action_model.predict_action(last_hidden, state)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}

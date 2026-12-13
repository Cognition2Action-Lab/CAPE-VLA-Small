# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025]. 

"""
Qwen-OFT Framework

A lightweight implementation that uses an action special token to parallelly predict continuous actions
conditioned on multi-view images plus a language instruction (shares parameters with the VLM).
Inspired by OpenVLA-OFT
Key Points:
  - Qwen2.5 vision-language backbone
  - Injects an action special token into the VLM
  - Continuous action prediction via L1 regression over the action special token hidden states


Note: How to add special tokens to Qwen2.5:
  download our model checkpoint with special tokens added: https://huggingface.co/StarVLA/Qwen2.5-VL-3B-Instruct-Action
  or /starVLA/model/modules/vlm/tools/add_qwen_special_tokens/README.md （adpat a little code)
  
"""
from typing import List
from tqdm import tqdm
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image

from cape_vla.training.trainer_utils import initialize_overwatch
from cape_vla.model.tools import FRAMEWORK_REGISTRY

logger = initialize_overwatch(__name__)


IGNORE_INDEX = -100

from cape_vla.model.framework.base_framework import baseframework
from cape_vla.model.modules.vlm import get_vlm_model
from cape_vla.model.modules.action_model.MLP_ActionHeader import get_action_model
from cape_vla.training.trainer_utils.trainer_tools import resize_images
from cape_vla.utils.mcc import simple_mcc_loss
from cape_vla.utils.action_noise import apply_action_noise_per_sample
@FRAMEWORK_REGISTRY.register("QwenOFT")
class Qwenvl_OFT(baseframework):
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

        config.framework.action_model.action_hidden_dim = self.qwen_vl_interface.model.config.hidden_size
        self.action_model = get_action_model(config=self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size
        self.hidden_dim = config.framework.action_model.action_hidden_dim
        
        self.action_token = "🔍"
        self.action_token_id = self.qwen_vl_interface.processor.tokenizer("🔍", add_special_tokens=False)["input_ids"][0]


        self.l1_loss = nn.L1Loss()

        self.enable_mcc = config.enable_mcc if hasattr(config, "enable_mcc") else False
        if hasattr(config, "sigma"):
            self.sigma = config.sigma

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
        

        action_tokens = self.action_token * self.chunk_len
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]


        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]


        with torch.autocast("cuda", dtype=torch.float32):

            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(
                last_hidden,
                input_ids,
                action_token_id=self.action_token_id,
            )
            pred_actions = self.action_model.predict_action(action_queries)


            actions = torch.tensor(
                np.array(actions), device=pred_actions.device, dtype=pred_actions.dtype
            )
            actions_target = actions[:, -(self.future_action_window_size+1):, :]
            pred_actions_noisy = apply_action_noise_per_sample(
                pred_actions,
                noise_enabled=output_action_noise_enabled,
                noise_types=output_action_noise_types,
                noise_severities=output_action_noise_severities,
                noise_seeds=output_action_noise_seeds,
            )


            action_loss = self.l1_loss(pred_actions_noisy, actions_target)

            if self.enable_mcc:
                mcc_loss = simple_mcc_loss(pred_actions_noisy, actions_target, sigma=self.sigma)
                
                output_dict = {
                    "action_loss": action_loss,
                    "mcc_loss": mcc_loss,
                }
            else:
                output_dict = {
                    "action_loss": action_loss,
                }

        return output_dict

    @torch.inference_mode()
    def predict_action(
        self,
        batch_images: List[List[Image.Image]],
        instructions: List[str],
        **kwargs: str,
    ) -> np.ndarray:
        """
        Inference: a single forward pass directly regresses future actions (without diffusion sampling).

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
    

        action_tokens = self.action_token* self.chunk_len
        prompt_suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{action_tokens}<action>."
        instructions = [instruction + prompt_suffix for instruction in instructions]


        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]


        with torch.autocast("cuda", dtype=torch.float32):
            input_ids = qwen_inputs.get("input_ids", None)
            action_queries = self._gather_action_token_embeddings(last_hidden, input_ids, action_token_id=self.action_token_id)
            pred_actions = self.action_model.predict_action(action_queries)

        normalized_actions = pred_actions.detach().cpu().numpy()
        return {"normalized_actions": normalized_actions}

    def _gather_action_token_embeddings(
        self,
        last_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        action_token_id=None,
    ) -> torch.Tensor:
        """
        Vectorized extraction of action token embeddings.

        This function avoids per-sample Python loops and selects, for each sample,
        the last `chunk_len` action placeholder tokens in the sequence.

        Args:
            last_hidden: Hidden states from the backbone, shape [B, L, H].
            input_ids: Token ids corresponding to the input sequence, shape [B, L].
            action_token_id: An integer token id or a collection of token ids
                corresponding to action placeholders.

        Returns:
            torch.Tensor:
                Action query embeddings of shape [B, chunk_len, H].
        """
        if action_token_id is None:
            raise ValueError("action_token_id must not be None")

        device = input_ids.device
        B, L, H = last_hidden.shape

        mask = self._build_action_token_mask(input_ids, action_token_id)

        counts = mask.sum(dim=1)
        if (counts < self.chunk_len).any():
            insufficient = (counts < self.chunk_len).nonzero(as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"Insufficient number of action tokens (< {self.chunk_len}) "
                f"for samples: {insufficient} | counts={counts.tolist()}"
            )


        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        masked_pos = torch.where(mask, idx, torch.full_like(idx, -1))


        topk_pos = masked_pos.topk(k=self.chunk_len, dim=-1).values
        selected_pos = topk_pos.sort(dim=-1).values


        expanded_index = selected_pos.unsqueeze(-1).expand(-1, -1, H)
        action_queries = last_hidden.gather(dim=1, index=expanded_index)

        return action_queries

    def _build_action_token_mask(
        self,
        input_ids: torch.Tensor,
        action_token_id=None,
    ) -> torch.Tensor:
        if action_token_id is None:
            raise ValueError("action_token_id must not be None")

        if isinstance(action_token_id, (list, tuple, set)):
            id_list = torch.tensor(
                list(action_token_id),
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
            return torch.isin(input_ids, id_list)

        return input_ids == action_token_id

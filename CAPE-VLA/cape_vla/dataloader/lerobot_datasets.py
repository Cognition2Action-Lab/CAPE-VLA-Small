from pathlib import Path
from typing import Sequence
from omegaconf import OmegaConf

from cape_vla.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset, LeRobotMixtureDataset
from cape_vla.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from cape_vla.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from cape_vla.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag


def collate_fn(batch):
    return batch


def make_LeRobotSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    use_all=True, 
    use_few=False, 
    few_shot_ratio=0.2, 
    use_imbalance=False,
    imbalance_ratio=0.25,
) -> LeRobotSingleDataset:
    """
    Make a LeRobotSingleDataset object.

    :param data_root_dir: The root directory of the dataset.
    :param data_name: The name of the dataset.
    :param robot_type: The robot type config to use.
    :param crop_obs_camera: Whether to crop the observation camera images.
    :return: A LeRobotSingleDataset object.
    """
    
    data_config = ROBOT_TYPE_CONFIG_MAP[robot_type]
    modality_config = data_config.modality_config()
    transforms = data_config.transform()
    dataset_path = data_root_dir / data_name
    if robot_type not in ROBOT_TYPE_TO_EMBODIMENT_TAG:
        print(f"Warning: Robot type {robot_type} not found in ROBOT_TYPE_TO_EMBODIMENT_TAG, using {EmbodimentTag.NEW_EMBODIMENT} as default")
        embodiment_tag = EmbodimentTag.NEW_EMBODIMENT
    else:
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[robot_type]
    return LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=modality_config,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        video_backend="torchvision_av",

        delete_pause_frame=delete_pause_frame,
        use_all=use_all, 
        use_few=use_few, 
        few_shot_ratio=few_shot_ratio, 
        use_imbalance=use_imbalance,
        imbalance_ratio=imbalance_ratio,
    )


def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    **kwargs: dict,
) -> LeRobotMixtureDataset:
    """
    Get a LeRobotMixtureDataset object.
    """
    data_root_dir = data_cfg.data_root_dir
    data_mix = data_cfg.data_mix
    mixture_spec = DATASET_NAMED_MIXTURES[data_mix]
    included_datasets, filtered_mixture_spec = set(), []
    for d_name, d_weight, robot_type in mixture_spec:  
        dataset_key = (d_name, robot_type)  
        if dataset_key in included_datasets:
            print(f"Skipping Duplicate Dataset: `{(d_name, d_weight, robot_type)}`")
            continue

        included_datasets.add(dataset_key)
        filtered_mixture_spec.append((d_name, d_weight, robot_type))

    dataset_mixture = []
    for d_name, d_weight, robot_type in filtered_mixture_spec:
        dataset_mixture.append((
            make_LeRobotSingleDataset(
                    Path(data_root_dir), d_name, robot_type, data_cfg.delete_pause_frame, 
                    data_cfg.use_all, data_cfg.use_few, data_cfg.few_shot_ratio, data_cfg.use_imbalance, data_cfg.imbalance_ratio,
                ), 
                d_weight
            )
        )

    return LeRobotMixtureDataset(
        dataset_mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        enable_image_noise=data_cfg.enable_image_noise,
        image_noise_type=data_cfg.image_noise_type,
        image_noise_severity=getattr(data_cfg, "image_noise_severity", "medium"),
        enable_action_noise=getattr(data_cfg, "enable_action_noise", False),
        action_noise_type=getattr(data_cfg, "action_noise_type", None),
        action_noise_severity=getattr(data_cfg, "action_noise_severity", "medium"),
        enable_environment_noise=getattr(data_cfg, "enable_environment_noise", False),
        environment_noise_type=getattr(data_cfg, "environment_noise_type", None),
        environment_noise_severity=getattr(data_cfg, "environment_noise_severity", "medium"),
        stochastic_noise_mode=getattr(data_cfg, "stochastic_noise_mode", "fixed"),
        stochastic_visual_noise_types=getattr(data_cfg, "stochastic_visual_noise_types", None),
        stochastic_action_noise_types=getattr(data_cfg, "stochastic_action_noise_types", None),
        stochastic_environment_noise_types=getattr(data_cfg, "stochastic_environment_noise_types", None),
        stochastic_noise_severities=getattr(data_cfg, "stochastic_noise_severities", None),
        stochastic_clean_probability=getattr(data_cfg, "stochastic_clean_probability", 0.0),
        stochastic_single_probability=getattr(data_cfg, "stochastic_single_probability", 0.0),
        stochastic_recovery_compositional_probability=getattr(
            data_cfg, "stochastic_recovery_compositional_probability", 0.0
        ),
        stochastic_recovery_noise_severities=getattr(data_cfg, "stochastic_recovery_noise_severities", None),
        stochastic_tri_modal_probability=getattr(data_cfg, "stochastic_tri_modal_probability", 0.0),
        stochastic_recovery_tri_modal_probability=getattr(data_cfg, "stochastic_recovery_tri_modal_probability", 0.0),
        stochastic_visual_modality_weight=getattr(data_cfg, "stochastic_visual_modality_weight", 1.0),
        stochastic_action_modality_weight=getattr(data_cfg, "stochastic_action_modality_weight", 1.0),
        stochastic_environment_modality_weight=getattr(data_cfg, "stochastic_environment_modality_weight", 1.0),
        action_noise_apply_to_output=getattr(data_cfg, "action_noise_apply_to_output", False),
        **kwargs,
    )

from contextlib import contextmanager

import numpy as np

from ..utils.eval_noise import (
    apply_image_perturbation as apply_reference_image_perturbation,
    apply_robustvla_environment_noise_with_severity,
    apply_robustvla_image_noise_with_severity,
)


def get_libero_image(obs):
    img = obs["agentview_image"]
    return img[::-1, ::-1]


@contextmanager
def temp_numpy_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def apply_image_perturbation(image, category, ptype, variant, seed=0, past_image_list=None):
    return apply_reference_image_perturbation(
        image=image,
        category=category,
        ptype=ptype,
        variant=variant,
        seed=seed,
        past_image_list=past_image_list,
    )


def apply_scrt_image_perturbation(image, noise_type, severity="medium", seed=0):
    return apply_robustvla_image_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity=severity,
        seed=seed,
    )


def apply_scrt_environment_perturbation(image, noise_type, severity="medium", seed=0):
    return apply_robustvla_environment_noise_with_severity(
        image=image,
        noise_type=noise_type,
        severity=severity,
        seed=seed,
    )

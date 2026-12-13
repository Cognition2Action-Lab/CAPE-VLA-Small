# Usage

Activate the Python environment and configure the dataset and language model paths.

```bash
conda activate vla_tmee_small
export LIBERO_DATA_ROOT=/path/to/datasets
export TEXT_EMBEDDING_MODEL_PATH=/path/to/bert-base-cased
```

`LIBERO_DATA_ROOT` contains the `libero_spatial`, `libero_object`, `libero_goal` and `libero_10` dataset folders. Set `CONDA_ENV` to activate an environment from a launcher.

## Training for LIBERO

The launcher takes a backbone followed by a LIBERO suite. Supported backbones are `transformer`, `rnn` and `dp`. Use `libero_all_split` to train a separate policy for each of the four suites.

```bash
bash scripts/all/libero/train/train_libero_mcc.sh transformer libero_spatial
bash scripts/all/libero/train/train_cape_vla.sh transformer libero_all_split
```

Set `SEEDS` and `VISIBLE_GPUS` for multiple seeds or GPUs.

```bash
SEEDS=0,1 VISIBLE_GPUS=0,1,2,3 \
  bash scripts/all/libero/train/train_cape_vla.sh transformer libero_all_split
```

All four stages optimize MCC. The default bandwidth is `MCC_SIGMA=0.5` and the loss weight is `MCC_WEIGHT=0.5`. Set `MCC_METHOD=rsht` for rational-quadratic MCC. The default training ratio is `TRAIN_RATIO=1.0`.

| SRCT phase | Epochs | Perturbations per example | Severity |
| --- | --- | --- | --- |
| Clean | 5 | Clean demonstrations | — |
| Atomic | 10 | One channel | Low |
| Compositional | 20 | Two channels (90%) or three (10%) | Low |
| Recovery | 15 | Clean (90%) or two channels (10%) | Low |

Set `STAGE1_EPOCHS`, `STAGE2_EPOCHS`, `STAGE3_EPOCHS` and `STAGE4_EPOCHS` to change stage lengths. Each stage loads the preceding stage's weights and resets optimizer state. Rerunning the command skips stages with a final checkpoint.

The default output root is `outputs/libero_scrt_low`. Set `OUTPUT_ROOT` to choose another directory.

| Channel | Training perturbations |
| --- | --- |
| Visual | `blur`, `image_shift`, `enhanced_color_jitter`, `image_rotation` |
| Action | `gaussian`, `impulse`, `uniform`, `salt_pepper` |
| Environment | `shadow`, `object_occlusion` |

SRCT gives the three channels equal sampling weight. Every perturbed channel uses low severity.

## Evaluation for LIBERO

Keep `model_final.ckpt` and `config.yaml` together in the stage directory. The evaluator takes the stage directory or its `model_final.ckpt`, followed by the suite and optional Hydra overrides.

```bash
CKPT=outputs/libero_scrt_low/bc_mcc_policy/transformer/libero_spatial/ratio1.0/baseline_mcc/sigma0.5/seed0/stage4_recovery_random

bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=clean

bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=visual_only eval.visual_noise=blur

bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=action_only eval.action_noise=gaussian

bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=env_only eval.environment_noise=shadow

bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=mixed_action_visual \
  eval.visual_noise=blur eval.action_noise=gaussian

bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=mixed_all \
  eval.visual_noise=blur eval.action_noise=gaussian eval.environment_noise=shadow
```

Evaluation uses low severity for every perturbation. Supported conditions also include `mixed_action_environment` and `mixed_visual_environment`. Use `libero_all` to evaluate the supplied checkpoint on all four suites.

Run the atomic, compositional or unseen perturbation sets for the suite stored in the checkpoint configuration.

```bash
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" clean
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" single
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" mixed
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" unseen
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" all
```

`single` runs 10 atomic cases. `mixed` runs eight combinations. `unseen` runs 11 cases. `all` includes the clean case and all three perturbation sets. Results are saved in separate directories for each case. The evaluator skips cases with a saved summary.

The default evaluation uses 50 episodes per task and one environment at a time. Supply `env.env_num` and `env.num_env_rollouts` to change these values.

```bash
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial \
  eval.noise_condition=clean env.env_num=50 env.num_env_rollouts=1
```


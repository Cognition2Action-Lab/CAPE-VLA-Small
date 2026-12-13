# Usage

Prepare the [LIBERO datasets](DOWNLOAD_DATASET.md) and [Qwen3-VL backbone](DOWNLOAD_MODEL.md), activate the environment, and run the commands from the `CAPE-VLA/` subdirectory of this repository.

## 1. Training for LIBERO

The launcher takes the model name followed by the suite. Use `pi` for Qwen-π₀. Choose `libero_spatial`, `libero_object`, `libero_goal` or `libero_10` for a single suite. Use `libero_all` to train one policy jointly or `libero_all_split` to train a separate policy for each suite.

```bash
bash scripts/all/libero/train/train_libero_mcc.sh pi libero_all
```

Set `BASE_VLM` and `DATA_ROOT` if your local paths differ from the preparation guides. The default run uses eight GPUs (`NUM_PROCESSES`), 16 examples per device (`BATCH_PER_DEVICE`) and eight actions per chunk. All four stages use Gaussian AC-MCC with bandwidth `sigma=10`.

| SRCT phase | Updates | Perturbations per example | Severity |
| --- | ---: | --- | --- |
| I · Clean | 6,000 | Clean demonstrations | — |
| II · Atomic | 12,000 | One channel | Low, medium or high |
| III · Compositional | 9,000 | Two channels (90%) or three (10%) | Low, medium or high |
| IV · Recovery | 9,000 | Clean (90%) or two channels (10%) | Low or medium for perturbed examples |

The sampler gives the three channels equal weight. It draws one type and one severity for each selected channel.

| Channel | Training perturbations |
| --- | --- |
| Visual | `blur`, `image_shift`, `enhanced_color_jitter`, `image_rotation` |
| Action | `gaussian`, `impulse`, `uniform`, `salt_pepper` |
| Environment (applied to images) | `shadow`, `object_occlusion` |

Each stage loads the previous stage’s final weights and starts a new scheduler. Rerunning the command skips stages with a saved final checkpoint. An interrupted stage restarts from the previous completed stage. Set a fresh `OUTPUT_ROOT` for an independent run.

## 2. Evaluation for LIBERO

Set `LIBERO_HOME` to the LIBERO checkout before evaluation. `LIBERO_CONFIG_PATH` defaults to `$LIBERO_HOME/libero`.

Keep the checkpoint under the run directory with its `config.yaml` and `dataset_statistics.json`. For a joint run with the default configuration, these examples evaluate all four suites under clean, atomic and combined perturbations.

```bash
CKPT=outputs/pi/2B/libero_all/ac_mcc/stage4_recovery_random/bs128_steps9000/cape_vla_ac_mcc_stage4_recovery_random/final_model/pytorch_model.pt
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_all --args.condition clean
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_all --args.condition visual_only --args.visual-noise blur --args.severity medium
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_all --args.condition action_only --args.action-noise gaussian --args.severity medium
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_all --args.condition env_only --args.environment-noise shadow --args.severity medium
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_all --args.condition mixed_action_visual --args.visual-noise blur --args.action-noise gaussian --args.severity medium
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_all --args.condition mixed_all --args.visual-noise blur --args.action-noise gaussian --args.environment-noise shadow --args.severity medium
```

`clean` evaluates without perturbations. `visual_only`, `action_only` and `env_only` evaluate atomic perturbations. `mixed_action_visual`, `mixed_action_environment`, `mixed_visual_environment` and `mixed_all` evaluate two- or three-channel combinations. Each command tests the specified perturbation types and severity. Run additional commands for other types or severity levels.

The evaluator accepts a final checkpoint from any SRCT phase. To compare phase progression, point `CKPT` to each phase’s `final_model/pytorch_model.pt` and run the same conditions.

The default evaluation uses 50 trials per task and eight parallel environments. Set `--args.num-trials-per-task` or `--args.num-parallel-envs` to adjust these values. If the checkpoint has multiple action normalization keys, supply the matching key from `dataset_statistics.json` with `--args.unnorm-key`.

Results are written under the run’s `eval/` directory. Use `--args.log-path` to change it. Completed runs write a `.log` file. An interrupted run leaves a `.partial` file and can be restarted with the same command.

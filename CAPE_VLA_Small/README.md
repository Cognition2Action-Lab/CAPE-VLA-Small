# CAPE-VLA Small-Model Experiments

This repository contains LIBERO training and evaluation code for small VLA policies using MCC and Structured Robust Curriculum Training (SRCT).

## Installation

Follow [INSTALL.md](documents/INSTALL.md) to configure the Python environment, LIBERO simulator, dataset and language model.

## Training and evaluation

Use [USAGE.md](documents/USAGE.md) for baseline MCC training, staged SRCT training, clean evaluation and atomic or compositional perturbation evaluation.

## Perturbations

SRCT uses low-severity visual, action and environment perturbations. The four stages are clean training, atomic perturbations, compositional perturbations and recovery.

```bash
bash scripts/all/libero/train/train_cape_vla.sh transformer libero_spatial

CKPT=outputs/libero_scrt_low/bc_mcc_policy/transformer/libero_spatial/ratio1.0/baseline_mcc/sigma0.5/seed0/stage4_recovery_random
bash scripts/all/libero/eval/eval_libero.sh "$CKPT" libero_spatial eval.noise_condition=clean
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" single
bash scripts/all/libero/eval/eval_libero_disturb.sh "$CKPT" mixed
```

## License

See [LICENSE](LICENSE).

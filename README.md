# CAPE-VLA

**Correntropy-Based Progressive Robust Learning for Continuous-Action VLA Models**

[Project website](https://cognition2action-lab.github.io/CAPE-VLA/) · [Interactive method](https://cognition2action-lab.github.io/CAPE-VLA/#method) · [Real-robot demos](https://cognition2action-lab.github.io/CAPE-VLA/#real-world) · [Citation](#citation)

Dakai Wang\*, Shuanghao Bai\*, Lei Xing†, Haoran Zhang, Wanqi Zhou, Yicong He, Badong Chen<br>
Institute of Artificial Intelligence and Robotics, Xi’an Jiaotong University<br>
\* Equal contribution · † Corresponding author

CAPE-VLA trains continuous-action robot policies to handle disturbances in observations, actions, and the environment. **Structured Robust Curriculum Training (SRCT)** introduces single and combined perturbations after the policy has learned from clean demonstrations. Training ends with a recovery phase dominated by clean data. **Action-Chunk Maximum Correntropy Criterion (AC-MCC)** limits how strongly large action errors influence each update. The inference architecture stays the same.

[![CAPE-VLA training pipeline showing the curriculum and action-chunk objective](docs/assets/img/fig2.png)](https://cognition2action-lab.github.io/CAPE-VLA/#method)

## Choose an implementation

| Implementation | Models | Guides |
| --- | --- | --- |
| [CAPE-VLA](CAPE-VLA/README.md) | Qwen-π₀ with Qwen3-VL-2B-Instruct | [Install](CAPE-VLA/documents/INSTALL.md) · [Data](CAPE-VLA/documents/DOWNLOAD_DATASET.md) · [Backbone](CAPE-VLA/documents/DOWNLOAD_MODEL.md) · [Train and evaluate](CAPE-VLA/documents/USAGE.md) |
| [CAPE-VLA Small](CAPE_VLA_Small/README.md) | Transformer, RNN, and diffusion policies | [Install](CAPE_VLA_Small/documents/INSTALL.md) · [Data](CAPE_VLA_Small/documents/DOWNLOAD_DATASET.md) · [Language model](CAPE_VLA_Small/documents/DOWNLOAD_MODEL.md) · [Train and evaluate](CAPE_VLA_Small/documents/USAGE.md) |

Clone the repository once. Follow the setup guide for your selected implementation and run its commands from that subdirectory.

```bash
git clone https://github.com/Cognition2Action-Lab/CAPE-VLA.git
cd CAPE-VLA
```

After setup, run either example from the repository root. Each command enters its implementation directory for one run.

```bash
# Train Qwen-π₀ jointly on the four LIBERO suites
(cd CAPE-VLA && bash scripts/all/libero/train/train_libero_mcc.sh pi libero_all)

# Train a small Transformer on LIBERO-Spatial
(cd CAPE_VLA_Small && bash scripts/all/libero/train/train_cape_vla.sh transformer libero_spatial)
```

## Explore the results

In the [Kinova Gen3 experiments](https://cognition2action-lab.github.io/CAPE-VLA/#real-world), mean task success rose from **26.6% to 65.6%** over 192 trials per method. Select a task to play its video. The chart below the player switches between averages and a breakdown by perturbation.

The [project website](docs/index.html) is a static site served from `main` → `/docs` on GitHub Pages. To preview it locally, run the following command from the repository root and open [localhost:8000](http://127.0.0.1:8000/). The preview only requires Python 3.

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

## Citation

```bibtex
@article{wang2026capevla,
  title   = {CAPE-VLA: Correntropy-Based Progressive Robust Learning for Continuous-Action VLA Models},
  author  = {Wang, Dakai and Bai, Shuanghao and Xing, Lei and Zhang, Haoran and Zhou, Wanqi and He, Yicong and Chen, Badong},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements

The implementation builds on prior work from VLA-TMEE, starVLA, and CronusVLA. Please consult the component README files for their detailed references and licenses.

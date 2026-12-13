# <img src="assets/logo.png" width="60" alt="Cognition2Action Lab"> CAPE-VLA: Correntropy-Based Progressive Robust Learning for Continuous-Action VLA Models

[Installation](documents/INSTALL.md) · [Training and evaluation](documents/USAGE.md)

[Dakai Wang\*](https://openreview.net/profile?id=~Dakai_Wang1), [Shuanghao Bai\*](https://openreview.net/profile?id=~Shuanghao_Bai1), [Lei Xing†](https://openreview.net/profile?id=~Lei_Xing5), [Haoran Zhang](https://openreview.net/profile?id=~Haoran_Zhang63), [Wanqi Zhou](https://openreview.net/profile?id=~Wanqi_Zhou2), [Yicong He](https://openreview.net/profile?id=~Yicong_He1), [Badong Chen](https://openreview.net/profile?id=~Badong_Chen1)

\* Equal contribution. † Corresponding author.

## 🔥 Key Features

1. Action-Chunk Maximum Correntropy Criterion (AC-MCC) uses Gaussian correntropy to limit the influence of large residuals when learning continuous actions.
2. Structured Robust Curriculum Training (SRCT) starts from clean demonstrations, introduces single and combined perturbations, and finishes with predominantly clean data.
3. The LIBERO launcher combines SRCT and AC-MCC for Qwen-π₀. The trained policy uses the original inference architecture.

## 🛠️ Installation

Set up the training environment and the LIBERO simulator with the [installation guide](documents/INSTALL.md).

## 💾 Data Preparation

Download the LIBERO demonstrations and configure the dataset path using the [dataset guide](documents/DOWNLOAD_DATASET.md).

## 💻 Model Preparation

Prepare the Qwen3-VL-2B-Instruct backbone with the [model guide](documents/DOWNLOAD_MODEL.md).

## 📈 Usage

Train on one LIBERO suite or all four, then evaluate the checkpoint on clean or perturbed rollouts. The [usage guide](documents/USAGE.md) lists commands and perturbation settings.


## 📝 Citation

```bibtex
@misc{wang_cape_vla,
  title  = {{CAPE-VLA}: Correntropy-Based Progressive Robust Learning for Continuous-Action {VLA} Models},
  author = {Wang, Dakai and Bai, Shuanghao and Xing, Lei and Zhang, Haoran and Zhou, Wanqi and He, Yicong and Chen, Badong}
}
```

## 🙏 Acknowledgements

Built upon [VLA-TMEE](https://github.com/Cognition2ActionLab/VLA-TMEE) and [starVLA](https://github.com/starVLA/starVLA), with image perturbations adapted from [CronusVLA](https://github.com/LiHaoHN/SimX-OR).

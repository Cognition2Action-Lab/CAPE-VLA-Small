## Environment setup

The reference setup uses Python 3.10, PyTorch 2.2.0 and CUDA 11.8 on Linux with an NVIDIA GPU.

```bash
conda create -n vla_tmee_small python=3.10
conda activate vla_tmee_small
pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Install the simulator libraries and LIBERO.

```bash
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/lib/nvidia:/usr/local/cuda/lib64
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6

sudo apt install libegl1-mesa libegl1-mesa-dev libgl1-mesa-glx libglfw3 libglfw3-dev libglew-dev libosmesa6 libosmesa6-dev libgles2-mesa
conda install -c conda-forge mesalib
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e .
```

Download the LIBERO demonstrations and `bert-base-cased` model using the guides in this directory. Set their paths before training.

```bash
export LIBERO_DATA_ROOT=/path/to/datasets
export TEXT_EMBEDDING_MODEL_PATH=/path/to/bert-base-cased
```

`LIBERO_DATA_ROOT` must contain the `libero_spatial`, `libero_object`, `libero_goal` and `libero_10` directories. The training launcher uses the active Conda environment. Set `CONDA_ENV=vla_tmee_small` to activate it when launching from a shell without an active Conda environment.

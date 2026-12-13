# Installation

From the `CAPE-VLA/` subdirectory of this repository on Linux with NVIDIA CUDA, create the Python environment and install a CUDA build of PyTorch 2.6.0 and torchvision 0.21.0 compatible with your driver. Then install the remaining packages.

~~~bash
conda create -n cape-vla python=3.10 -y
conda activate cape-vla
sudo apt-get install libegl1-mesa-dev libglu1-mesa
python -m pip install -r requirements.txt
python -m pip install flash-attn --no-build-isolation
python -m pip install -e .
~~~

For evaluation, install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and its simulation dependencies in an environment that can load the policy. Configure LIBERO to find the BDDL files, assets and initial states in that checkout.

Set the LIBERO paths in the shell used for evaluation.

~~~bash
export LIBERO_HOME=/path/to/LIBERO
export LIBERO_CONFIG_PATH="$LIBERO_HOME/libero"
export PYTHONPATH="$PWD:$LIBERO_HOME:$PYTHONPATH"
~~~

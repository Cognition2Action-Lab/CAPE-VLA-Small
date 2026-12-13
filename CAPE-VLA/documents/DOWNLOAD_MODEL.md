# Qwen3-VL backbone

The helper downloads Qwen3-VL-2B-Instruct. For an existing local copy, set BASE_VLM to its directory.

~~~bash
export MODEL_ROOT="$PWD/playground/pretrained_models"
python cape_vla/utils/download_qwen3_vl_models.py
export BASE_VLM="$MODEL_ROOT/Qwen3-VL-2B-Instruct"
~~~

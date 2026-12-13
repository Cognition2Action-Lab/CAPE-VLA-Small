# LIBERO demonstrations

The helper downloads the LeRobot versions of Spatial, Goal, Object and LIBERO-10 from IPEC-COMMUNITY. Copy the modality mapping into each suite.

~~~bash
export DATA_ROOT="$PWD/playground/Datasets/LEROBOT_LIBERO_DATA"
python cape_vla/utils/download_libero_datasets.py
for suite in libero_goal libero_object libero_spatial libero_10; do
  cp examples/LIBERO/modality.json "$DATA_ROOT/${suite}_no_noops_1.0.0_lerobot/meta/modality.json"
done
~~~

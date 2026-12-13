.PHONY: check

check:
	python -m compileall -q cape_vla deployment examples
	bash -n scripts/all/libero/train/train_libero_mcc.sh
	bash -n scripts/all/libero/train/train_cape_vla.sh
	bash -n scripts/all/libero/eval/eval_libero.sh

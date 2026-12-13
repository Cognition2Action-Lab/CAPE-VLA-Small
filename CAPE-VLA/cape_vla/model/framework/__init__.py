from importlib import import_module

from cape_vla.model.tools import FRAMEWORK_REGISTRY


def build_framework(cfg):
    name = cfg.framework.get("name") or cfg.framework.framework_py
    modules = {
        "QwenPI": "QwenPI",
        "QwenGR00T": "QwenGR00T",
        "Qwen-Dual": "QwenDual",
        "QwenOFT": "QwenOFT",
    }
    if name not in FRAMEWORK_REGISTRY._registry and name in modules:
        import_module(f".{modules[name]}", __name__)
    if name not in FRAMEWORK_REGISTRY._registry:
        raise ValueError(f"Unknown framework: {name}")
    return FRAMEWORK_REGISTRY[name](cfg)


__all__ = ["build_framework", "FRAMEWORK_REGISTRY"]

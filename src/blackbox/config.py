import os
from typing import Any, Dict

import yaml


DEFAULT_CONFIG_PATH = os.path.join("configs", "default.yaml")


def load_config(root_dir: str, path: str = "") -> Dict[str, Any]:
    if not path:
        path = os.path.join(root_dir, DEFAULT_CONFIG_PATH)
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    backend_override = os.getenv("BLACKBOX_LLM_BACKEND")
    if backend_override:
        config["llm"]["backend"] = backend_override
    asr_device_override = os.getenv("BLACKBOX_ASR_DEVICE")
    if asr_device_override:
        config["asr"]["device"] = asr_device_override
    asr_compute_override = os.getenv("BLACKBOX_ASR_COMPUTE_TYPE")
    if asr_compute_override:
        config["asr"]["compute_type"] = asr_compute_override
    return config

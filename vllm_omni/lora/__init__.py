# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

__all__ = ["FilesystemLoRALoader", "LoRALoader"]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from vllm_omni.lora.loader import FilesystemLoRALoader, LoRALoader

    value = FilesystemLoRALoader if name == "FilesystemLoRALoader" else LoRALoader
    globals()[name] = value
    return value

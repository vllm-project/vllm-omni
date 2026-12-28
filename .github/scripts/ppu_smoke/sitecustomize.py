# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observe completed Ring calls in the spawned smoke-test workers."""

import os
import sys
from functools import wraps
from importlib.abc import MetaPathFinder
from importlib.machinery import PathFinder

TARGETS = {
    "vllm_omni.diffusion.attention.backends.ring_flash_attn": "ring_flash_attn_func",
    "vllm_omni.diffusion.attention.backends.ring_pytorch_attn": "ring_pytorch_attn_func",
}


def observe(function):
    seen = set()

    @wraps(function)
    def forward(*args, **kwargs):
        result = function(*args, **kwargs)
        query = args[0] if args else kwargs["q"]
        signature = (tuple(query.shape), kwargs.get("attn_type"))
        if signature not in seen:
            import torch.distributed as dist

            seen.add(signature)
            print(
                f"PPU_SMOKE_RING rank={dist.get_rank()} group_size={dist.get_world_size(kwargs['group'])} "
                f"function={function.__name__} attn_type={signature[1]} q_shape={signature[0]}",
                flush=True,
            )
        return result

    return forward


class RingObserver(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return spec
        execute = spec.loader.exec_module
        function_name = TARGETS[fullname]

        def exec_module(module):
            execute(module)
            setattr(module, function_name, observe(getattr(module, function_name)))

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("PPU_SMOKE_TRACE_RING") == "1":
    sys.meta_path.insert(0, RingObserver())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Select the backend for Breeze's model-local compilation."""

from collections.abc import Callable
from typing import Any, TypeVar

import torch

from vllm_omni.platforms import current_omni_platform

_F = TypeVar("_F", bound=Callable[..., Any])


def compile_breeze(fn: _F, **kwargs: Any) -> _F:
    """Use the existing eager callables on Ascend without global Dynamo changes."""
    if current_omni_platform.is_npu():
        return fn
    return torch.compile(fn, **kwargs)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Preserve Python-side parameter metadata when swapping storage."""

from types import MemberDescriptorType

from torch import nn


def copy_parameter_metadata(source: nn.Parameter, replacement: nn.Parameter) -> None:
    """Copy populated subclass slots and instance attributes before swap_tensors."""
    for cls in type(source).__mro__:
        if cls is nn.Parameter:
            break
        for slot in vars(cls).values():
            if isinstance(slot, MemberDescriptorType):
                try:
                    value = slot.__get__(source)
                except AttributeError:
                    continue
                slot.__set__(replacement, value)
    replacement.__dict__.update(source.__dict__)

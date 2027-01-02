# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve hook targets for sequence parallelism and MixFusion."""

from collections.abc import Callable

import torch.nn as nn


def resolve_module_path(
    model: nn.Module,
    name: str,
    *,
    skip: Callable[[nn.Module], bool] | None = None,
) -> list[nn.Module]:
    """Resolve a dotted module path, expanding one ModuleList wildcard.

    ``skip`` is checked before descending into each module. This supports
    pipeline stages where omitted layers should not become hook targets.
    """
    if name.count("*") > 1:
        raise ValueError("Wildcard '*' can only be used once in the name")

    def visit(module: nn.Module, remaining_name: str) -> list[nn.Module]:
        if skip is not None and skip(module):
            return []
        if remaining_name == "":
            return [module]

        first_atom, tail = remaining_name.split(".", 1) if "." in remaining_name else (remaining_name, "")
        if first_atom == "*":
            if not isinstance(module, nn.ModuleList):
                raise ValueError("Wildcard '*' can only be used with ModuleList")
            return [target for child in module for target in visit(child, tail)]
        if not hasattr(module, first_atom):
            raise ValueError(f"'{first_atom}' is not a submodule of '{module.__class__.__name__}'")
        child = getattr(module, first_atom)
        if not isinstance(child, nn.Module):
            raise ValueError(f"'{first_atom}' is not a submodule of '{module.__class__.__name__}'")
        return visit(child, tail)

    return visit(model, name)

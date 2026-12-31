# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Kohya flattened target names resolved against actual catalog module paths."""

import torch

from ...components import AdapterLocation, ComponentCatalog
from ...errors import PreflightError
from .diffusers import DiffusersFormat, adapter_file
from .types import (
    AdapterEntry,
    AdapterReader,
    Difference,
    TensorRef,
    references,
)


class KohyaFormat(DiffusersFormat):
    """Reuse generic arithmetic after unambiguous Kohya header normalization."""

    name = "kohya"

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Recognize down/up names before the broader generic A/B converter."""
        refs, _ = references(adapter_file(location))
        return any(
            key.endswith((".lora_down.weight", ".lora_up.weight"))
            or key.startswith(("lora_unet_", "lora_te_", "lora_te1_", "lora_te2_"))
            for key in refs
        )

    def target(self, module: str, catalog: ComponentCatalog) -> str:
        """Resolve flattened names without guessing which underscores were dots."""
        if not module.startswith(("lora_unet_", "lora_te_", "lora_te1_", "lora_te2_")):
            return super().target(module, catalog)
        role, _, suffix = module.removeprefix("lora_").partition("_")
        encoder = {"te1": "text_encoder", "te2": "text_encoder_2"}.get(role)
        candidates = []
        for entry in catalog.entries.values():
            if entry.decl.role != ("dit" if role == "unet" else "text_encoder"):
                continue
            public_name = entry.decl.name if len(entry.roots) == 1 else None
            for root in entry.roots:
                if encoder is not None and encoder not in (public_name, root.rpartition(".")[2]):
                    continue
                prefix = root + "." if root else ""
                for tensor in entry.tensors:
                    if not tensor.name.startswith(prefix) or not tensor.name.endswith(".weight"):
                        continue
                    path = tensor.name.removesuffix(".weight")
                    if path.removeprefix(prefix).replace(".", "_") == suffix:
                        candidates.append(tensor.name)
        if len(set(candidates)) != 1:
            raise PreflightError("ambiguous or unknown Kohya adapter target", where=module)
        return candidates[0]

    def delta(self, entry: AdapterEntry, reader: AdapterReader, device: torch.device) -> torch.Tensor:
        """Match the legacy Kohya converter's balanced intrinsic alpha scaling."""
        term = entry.terms[0]
        if isinstance(term, Difference):
            return reader.read_adapter(term.value, device)
        factor_device = torch.device("cpu") if isinstance(term.scale, TensorRef) else device
        a, b = reader.read_adapter(term.a, factor_device), reader.read_adapter(term.b, factor_device)
        if isinstance(term.scale, TensorRef):
            down = reader.read_adapter(term.scale, torch.device("cpu")).item() / a.shape[0]
            up = 1.0
            while 0 < abs(down) * 2 < up:
                down *= 2
                up /= 2
            a, b = a * down, b * up
        elif term.scale != 1.0:
            a = a * term.scale
        return b.to(device=device) @ a.to(device=device)

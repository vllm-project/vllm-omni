# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Diffusers and PEFT factor headers with intrinsic alpha scaling."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import torch

from vllm_omni.diffusion.model_loader.construct import WeightSource

from ...components import AdapterLocation, ComponentCatalog
from ...errors import PreflightError
from .types import (
    AdapterEntry,
    AdapterManifest,
    AdapterReader,
    Difference,
    LowRank,
    TensorRef,
    check_pair,
    references,
)


def adapter_file(location: AdapterLocation) -> Path:
    """Resolve one adapter through the existing checkpoint resolver when remote."""
    path = Path(location.location).expanduser()
    if path.is_file():
        if location.filename is not None and location.filename != path.name:
            raise PreflightError("adapter filename does not match file location", where=str(path))
        return path
    if not path.is_dir():
        from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf

        folder = download_weights_from_hf(
            location.location, None, [location.filename or "*.safetensors"], location.revision
        )
        return adapter_file(replace(location, location=folder))
    if location.filename is not None:
        return path / location.filename
    preferred = path / "adapter_model.safetensors"
    if preferred.is_file():
        return preferred
    files = sorted(path.glob("*.safetensors"))
    if len(files) != 1:
        raise PreflightError("adapter must select one safetensors file", where=str(path))
    return files[0]


def normalize(name: str) -> str:
    """Remove exporter wrappers while retaining component-qualified paths."""
    return (
        name.removeprefix("base_model.model.")
        .replace(".lora_down.weight", ".lora_A.weight")
        .replace(".lora_up.weight", ".lora_B.weight")
        .replace(".lora_A.default.", ".lora_A.")
        .replace(".lora_B.default.", ".lora_B.")
    )


class DiffusersFormat:
    """Header converter and native-dtype factor arithmetic for generic fusion."""

    name = "diffusers"
    fusable = True
    overlayable = True

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Recognize A/B signatures, including malformed unpaired artifacts."""
        refs, _ = references(adapter_file(location))
        return any(normalize(key).endswith((".lora_A.weight", ".lora_B.weight", ".lora_B.bias")) for key in refs)

    def target(self, module: str, catalog: ComponentCatalog) -> str:
        """Retain checkpoint-relative names; Loader owns the request's component scope."""
        return module + ".weight"

    def manifest(self, location: AdapterLocation, catalog: ComponentCatalog) -> AdapterManifest:
        """Validate paired headers and defer alpha tensor values until writing."""
        refs, _ = references(adapter_file(location))
        normalized = {normalize(key): ref for key, ref in refs.items()}
        if len(normalized) != len(refs):
            raise PreflightError("duplicate normalized adapter keys", where=location.location)
        pairs: dict[str, dict[str, TensorRef]] = {}
        for key, ref in normalized.items():
            for suffix, role in (
                (".lora_A.weight", "a"),
                (".lora_B.weight", "b"),
                (".alpha", "alpha"),
                (".lora_B.bias", "bias"),
                (".diff_b", "bias"),
                (".bias", "bias"),
            ):
                if key.endswith(suffix):
                    pair = pairs.setdefault(key[: -len(suffix)], {})
                    if role in pair:
                        raise PreflightError("duplicate adapter role", where=key)
                    pair[role] = ref
                    break
            else:
                raise PreflightError("unsupported adapter key", where=key)
        entries = []
        for module, pair in pairs.items():
            if ("a" in pair) != ("b" in pair) or "alpha" in pair and "a" not in pair:
                raise PreflightError("unpaired adapter factors", where=module)
            target = self.target(module, catalog)
            shape = None
            if "a" in pair:
                shape = check_pair(pair["a"], pair["b"], module)
                if pair["a"].header.dtype != pair["b"].header.dtype:
                    raise PreflightError("generic adapter factors must have matching dtypes", where=module)
                alpha = pair.get("alpha")
                if alpha is not None and math.prod(alpha.header.shape) != 1:
                    raise PreflightError("adapter alpha must be scalar", where=module)
                entries.append(AdapterEntry(target, (LowRank(pair["a"], pair["b"], alpha or 1.0),), shape))
            if "bias" in pair:
                bias = pair["bias"]
                if len(bias.header.shape) != 1 or shape is not None and bias.header.shape != (shape[0],):
                    raise PreflightError("adapter bias shape mismatch", where=module)
                entries.append(
                    AdapterEntry(target.removesuffix("weight") + "bias", (Difference(bias),), bias.header.shape)
                )
        return AdapterManifest(
            self.name, replace(location, filename=location.filename or adapter_file(location).name), tuple(entries)
        )

    def delta(self, entry: AdapterEntry, reader: AdapterReader, device: torch.device) -> torch.Tensor:
        """Match legacy alpha folding into B before the native-dtype product."""
        term = entry.terms[0]
        if isinstance(term, Difference):
            return reader.read_adapter(term.value, device)
        a = reader.read_adapter(term.a, device)
        factor_device = torch.device("cpu") if isinstance(term.scale, TensorRef) else device
        b = reader.read_adapter(term.b, factor_device)
        if isinstance(term.scale, TensorRef):
            b = b * (reader.read_adapter(term.scale, torch.device("cpu")).item() / a.shape[0])
        elif term.scale != 1.0:
            b = b * term.scale
        return b.to(device=device) @ a

    def combine(self, w: torch.Tensor, delta: torch.Tensor, stage_dtype: torch.dtype) -> torch.Tensor:
        """Round both operands to stage precision before addition."""
        return w.to(device=delta.device, dtype=stage_dtype) + delta.to(dtype=stage_dtype)

    def extra_sources(self, location: AdapterLocation) -> tuple[WeightSource, ...]:
        """Ordinary factor adapters introduce no standalone model weights."""
        return ()

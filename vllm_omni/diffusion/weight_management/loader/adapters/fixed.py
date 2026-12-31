# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Header converters for fixed LTX phase and LongCat DMD overlays."""

from __future__ import annotations

from dataclasses import replace

from ...components import AdapterLocation, ComponentCatalog
from ...errors import PreflightError
from .diffusers import DiffusersFormat, adapter_file
from .types import (
    AdapterEntry,
    AdapterManifest,
    LowRank,
    check_pair,
    references,
)


class LtxPhaseFormat(DiffusersFormat):
    """Map official phase-adapter names without changing native model callsites."""

    name = "ltx_phase"
    fusable = False
    overlayable = True

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Require the explicit fixed format rather than guessing a phase contract."""
        return location.format == self.name

    def target(self, module: str, catalog: ComponentCatalog) -> str:
        """Reuse the official-to-local mapping already used by the legacy parser."""
        from vllm_omni.diffusion.models.ltx2.ltx2_adapter_parser import _to_diffusers_module_name

        return _to_diffusers_module_name(module.removeprefix("diffusion_model.")) + ".weight"

    def manifest(self, location: AdapterLocation, catalog: ComponentCatalog) -> AdapterManifest:
        """Retain paired factors while excluding the official non-transformer head."""
        manifest = super().manifest(location, catalog)
        return replace(
            manifest,
            entries=tuple(
                entry
                for entry in manifest.entries
                if entry.checkpoint_name != "text_embedding_projection.aggregate_embed.weight"
            ),
        )


class LongcatDmdFormat(DiffusersFormat):
    """Decode LongCat's escaped paths, split factors and stored alpha scale."""

    name = "longcat_dmd"
    fusable = False
    overlayable = True

    def claim(self, location: AdapterLocation, catalog: ComponentCatalog) -> bool:
        """Recognize the DMD export's escaped module names from headers."""
        refs, _ = references(adapter_file(location))
        return any(key.startswith("lora___lorahyphen___") for key in refs)

    def manifest(self, location: AdapterLocation, catalog: ComponentCatalog) -> AdapterManifest:
        """Validate every split factor and preserve per-block A input segments."""
        refs, _ = references(adapter_file(location))
        entries = []
        consumed: set[str] = set()
        for key, a in refs.items():
            if not key.endswith(".lora_down.weight"):
                continue
            prefix = key.removesuffix(".lora_down.weight")
            module = prefix.removeprefix("lora___lorahyphen___").replace("___lorahyphen___", ".")
            plain = prefix + ".lora_up.weight"
            blocks = sorted(
                (name for name in refs if name.startswith(prefix + ".lora_up.blocks.")),
                key=lambda name: int(name.split(".")[-2]),
            )
            b_names = [plain] if plain in refs else blocks
            if not b_names or plain in refs and blocks:
                raise PreflightError("LongCat DMD requires a paired up tensor or ordered blocks", where=prefix)
            if blocks and blocks != [f"{prefix}.lora_up.blocks.{index}.weight" for index in range(len(blocks))]:
                raise PreflightError("LongCat DMD up blocks must be contiguous from zero", where=prefix)
            scale_key = prefix + ".alpha_scale"
            scale = refs.get(scale_key)
            if scale is not None and scale.header.shape not in ((), (1,)):
                raise PreflightError("LongCat alpha_scale must be scalar", where=prefix)
            terms = []
            output_size = 0
            for index, name in enumerate(b_names):
                b = refs[name]
                if not a.header.dtype.is_floating_point or not b.header.dtype.is_floating_point:
                    raise PreflightError("LongCat DMD factors must be floating point", where=prefix)
                rank = b.header.shape[1] if len(b.header.shape) == 2 else 0
                if len(b_names) == 1:
                    output_size, _ = check_pair(a, b, module)
                elif len(a.header.shape) != 2 or a.header.shape[0] != rank * len(b_names) or rank <= 0:
                    raise PreflightError("LongCat split A/B ranks do not agree", where=prefix)
                else:
                    output_size += b.header.shape[0]
                terms.append(LowRank(a, b, scale or 64.0 / rank, f"longcat:{index}:{len(b_names)}"))
            entries.append(AdapterEntry(module + ".weight", tuple(terms), (output_size, a.header.shape[1])))
            consumed.update((key, *b_names))
            if scale is not None:
                consumed.add(scale_key)
        if not entries or set(refs) != consumed:
            raise PreflightError("unpaired or unsupported LongCat DMD keys", where=location.location)
        return AdapterManifest(self.name, location, tuple(entries))

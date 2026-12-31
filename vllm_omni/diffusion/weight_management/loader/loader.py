# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""UnifiedLoader owns structure construction and its retained read-trap lifetime.

Native/custom constructors feed typed postcheck facts into catalog assembly.
Native safetensors preflight retains lazy streams for the subsequent writer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm_omni.diffusion.model_loader.construct import BufferSource, WeightDeclaration, WeightSource

from ..components import (
    ComponentCatalog,
    OverlaySlotDecl,
    TransientNeed,
    pipeline_of,
)
from ..errors import (
    BackendUnavailableError,
    ConstructionError,
    LifecycleError,
    PreflightError,
    WeightManagementError,
)
from ..interfaces import HostStorage, LoadTransaction, StartupContext
from .adapters import prepare_adapters
from .adapters.types import PreparedAdapters
from .catalog import (
    ComponentFacts,
    _canonical,
    _declarations,
    _index_modules,
    _join,
    _resolve,
    build_catalog,
)
from .context import StructureContext, swap_meta_parameter
from .file_sources import CheckpointViews
from .hsdp import HSDPPlan
from .manifest import FinalManifest, expected_manifest, metadata_digest
from .overlay import OverlayPlan
from .quant import QuantizationPlan
from .reader import NativeReader, Preflight
from .writer import NativeWriter

if TYPE_CHECKING:
    from ..offload import PlacementPlan


@dataclass(frozen=True)
class StructureFacts:
    """Typed rule/quant/overlay producer inputs consumed before catalog assembly.

    Dtype paths name parameters. Overlay exemptions name exact tensors, never
    whole modules. This object owns no lifetime beyond Loader construction.
    """

    final_dtypes: Mapping[str, torch.dtype] = field(default_factory=dict)
    components: Mapping[str, ComponentFacts] = field(default_factory=dict)
    overlay_slots: tuple[OverlaySlotDecl, ...] = ()
    overlay_tensors: tuple[torch.Tensor, ...] = ()
    dtype_violations: tuple[str, ...] = ()
    no_quantization: tuple[str, ...] = ()
    write_transient: TransientNeed = TransientNeed(0, 0)


def _modules(pipeline: nn.Module) -> dict[str, nn.Module]:
    return _index_modules(pipeline, _declarations(pipeline))[0]


def _sources(
    modules: Mapping[str, nn.Module], declarations: Mapping[int, WeightDeclaration]
) -> tuple[dict[str, str], frozenset[int]]:
    """Assign declared streams by identity and carve nested registered module roots."""
    canonical = _canonical(modules)
    weights: dict[int, set[int]] = {}
    data: dict[int, str] = {}
    sources: dict[str, str] = {}
    for identity, declaration in declarations.items():
        if identity != id(declaration.module) or identity not in canonical:
            raise ConstructionError("declared weight module is absent from pipeline and declared component roots")
        root = canonical[identity]
        for source in declaration.sources:
            if isinstance(source, WeightSource):
                if identity not in weights:
                    weights[identity] = {id(child) for child in declaration.module.modules()}
            elif isinstance(source, BufferSource):
                parent, _, name = source.buffer.rpartition(".")
                owner = _resolve(declaration.module, parent)
                path = _join(root, source.buffer)
                if (
                    not isinstance(owner, nn.Module)
                    or id(owner) not in canonical
                    or name not in owner._non_persistent_buffers_set
                    or (tensor := owner._buffers.get(name)) is None
                    or not tensor.is_meta
                ):
                    raise ConstructionError("BufferSource must name a registered meta nonpersistent buffer", where=path)
                if id(tensor) in data:
                    raise ConstructionError("duplicate source for nonpersistent buffer", where=path)
                data[id(tensor)] = path
                sources[path] = f"declared:{root}"
    for path, module in modules.items():
        candidates = [identity for identity, children in weights.items() if id(module) in children]
        owners = [
            identity
            for identity in candidates
            if not any(other != identity and other in weights[identity] for other in candidates)
        ]
        if len(owners) > 1:
            raise ConstructionError("multiple declared source owners", where=path)
        for name, tensor in (*module._parameters.items(), *module._buffers.items()):
            if tensor is None or name in module._non_persistent_buffers_set:
                continue
            if id(tensor) in data:
                raise ConstructionError("source-backed buffer aliases persistent state", where=data[id(tensor)])
            if owners:
                sources[_join(path, name)] = f"declared:{canonical[owners[0]]}"
    return sources, frozenset(data)


def _postcheck(modules: Mapping[str, nn.Module], data_ids: frozenset[int], facts: StructureFacts) -> None:
    """Apply final meta dtypes and reject real parameters or derived meta state."""
    tensors = {
        _join(path, name): parameter
        for path, module in modules.items()
        for name, parameter in module._parameters.items()
        if parameter is not None
    }
    selected: dict[int, torch.dtype] = {}
    for path, dtype in facts.final_dtypes.items():
        parameter = tensors.get(path)
        if parameter is None or not isinstance(dtype, torch.dtype):
            raise ConstructionError("invalid final-dtype parameter declaration", where=path)
        if id(parameter) in selected and selected[id(parameter)] != dtype:
            raise ConstructionError("tied parameter has conflicting final dtypes", where=path)
        selected[id(parameter)] = dtype
    for path, parameter in tensors.items():
        if not parameter.is_meta:
            raise ConstructionError("parameter retained real storage", where=path)
        swap_meta_parameter(parameter, selected.get(id(parameter)))
    exempt = data_ids | {id(tensor) for tensor in facts.overlay_tensors}
    violations: list[str] = []
    for path, module in modules.items():
        for name, value in vars(module).items():
            if name in ("_parameters", "_modules"):
                continue
            values = (
                value.items()
                if isinstance(value, dict)
                else enumerate(value)
                if isinstance(value, (list, tuple))
                else (("", value),)
            )
            for key, item in values:
                if isinstance(item, torch.Tensor) and item.is_meta and id(item) not in exempt:
                    violations.append(f"{path or '<pipeline>'}.{name}{f'[{key}]' if key != '' else ''}")
    if violations:
        raise ConstructionError(
            "meta buffers/attributes derived from weight values: " + ", ".join(violations),
            where=", ".join(violations),
            fix="use --weight-backend legacy or declare source-backed buffers",
        )


def _exception_location(error: BaseException) -> str:
    """Locate the innermost model frame for contextual constructor diagnostics."""
    result = "<constructor>"
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        module = frame.f_globals.get("__name__", "")
        if not module.startswith(
            ("torch", "transformers", "diffusers", "safetensors", "vllm_omni.diffusion.weight_management")
        ):
            result = f"{frame.f_code.co_filename}:{traceback.tb_lineno}/{frame.f_code.co_name}"
        traceback = traceback.tb_next
    return result


class UnifiedLoader:
    """Own one structure build and all construction resources until close()."""

    def __init__(self, ctx: StartupContext) -> None:
        """Retain startup inputs without claiming globals, pools, or other resources."""
        self.ctx = ctx
        self.context: StructureContext | None = None
        self._closed = False
        self._preflight: Preflight | None = None
        self._catalog: ComponentCatalog | None = None
        self._writer: NativeWriter | None = None
        self._quantization: QuantizationPlan | None = None
        self._registry_settings_pending = False
        self._adapters: PreparedAdapters | None = None
        self._overlay: OverlayPlan | None = None
        self._hsdp: HSDPPlan | None = None

    def _construct(self) -> nn.Module:
        """Invoke registered, custom or Diffusers structure constructors without placement."""
        if self.ctx.load_format == "diffusers":
            from .diffusers import build_diffusers_pipeline

            return build_diffusers_pipeline(self.ctx)
        if self.ctx.load_format == "default":
            from vllm_omni.diffusion.registry import initialize_model

            model = initialize_model(self.ctx.od_config)
            self._registry_settings_pending = True
            return model
        if self.ctx.load_format == "custom_pipeline":
            from vllm_omni.diffusion.config import set_current_diffusion_config
            from vllm_omni.diffusion.model_loader.diffusers_loader import _resolve_custom_pipeline_cls

            cls = _resolve_custom_pipeline_cls(self.ctx.custom_pipeline_name)
            with set_current_diffusion_config(self.ctx.od_config):
                return cls(od_config=self.ctx.od_config)
        raise BackendUnavailableError(
            f"structure construction for load_format={self.ctx.load_format!r} is unavailable",
            phase="build_structure",
            fix="use --weight-backend legacy",
        )

    def _structure_facts(self, model: nn.Module) -> StructureFacts:
        """Request later rule/quant/overlay producers only when the model needs them."""
        assert self.context is not None
        if any(value.rules is not None for value in self.context.declarations.values()):
            from .rules.execution import construction_facts

            return construction_facts(model, self.ctx, tuple(self.context.declarations.values()))
        return StructureFacts()

    def build_structure(self) -> tuple[nn.Module, ComponentCatalog]:
        """Build once, postcheck, and seal while retaining read traps until close.

        Failure restores all globals before propagating a contextual constructor
        error. Completeness diagnostics remain deferred to catalog planning.
        """
        if self._closed or self.context is not None:
            raise LifecycleError("Loader structure can be built only once")
        context = self.context = StructureContext()
        try:
            context.__enter__()
            from vllm.config import set_current_vllm_config
            from vllm.utils.torch_utils import set_default_torch_dtype

            with (
                set_current_vllm_config(self.ctx.vllm_config),
                set_default_torch_dtype(getattr(self.ctx.od_config, "dtype", torch.get_default_dtype())),
            ):
                model = self._construct()
            self._hsdp = HSDPPlan(model, self.ctx)
            from vllm_omni.platforms import current_omni_platform

            current_omni_platform.empty_cache()
            facts = self._structure_facts(model)
            modules = _modules(model)
            base_sources, data_ids = _sources(modules, context.declarations)
            excluded = {id(modules[path]) for path in facts.no_quantization}
            quantization = self._quantization = QuantizationPlan(
                {path: module for path, module in modules.items() if id(module) not in excluded}
            )
            _postcheck(modules, data_ids, facts)
            self._overlay = OverlayPlan(model, self.ctx.od_config)
            modules = _modules(model)
            facts = replace(
                facts,
                final_dtypes={},
                overlay_slots=facts.overlay_slots + self._overlay.overlay_slots,
                overlay_tensors=facts.overlay_tensors + self._overlay.overlay_tensors,
            )
            sources, data_ids = _sources(modules, context.declarations)
            _postcheck(modules, data_ids, facts)
            context.check_violations()
            catalog = build_catalog(
                model,
                sources=sources,
                overlay_slots=facts.overlay_slots,
                dtype_violations=facts.dtype_violations,
                component_facts=facts.components,
                write_transient=TransientNeed(
                    facts.write_transient.adapter_delta_bytes,
                    max(facts.write_transient.quant_layer_bytes, quantization.transient_bytes),
                ),
                tensor_replacements=quantization.catalog_outputs(base_sources),
                overlay=self._overlay,
            )
            assert self._hsdp is not None
            self._hsdp.record(model, catalog, quantization)
            if self._registry_settings_pending:
                from vllm_omni.diffusion.registry import _configure_model

                _configure_model(model, self.ctx.od_config)
                self._registry_settings_pending = False
                context.check_violations()
            self._adapters = prepare_adapters(self.ctx, model, catalog)
            peak = max(catalog.write_transient.adapter_delta_bytes, self._adapters.peak_bytes)
            catalog.write_transient = replace(catalog.write_transient, adapter_delta_bytes=peak)
            context.check_violations()
            context.seal()
            self._catalog = catalog
            return model, catalog
        except BaseException as exc:
            context.__exit__(type(exc), exc, exc.__traceback__)
            self._quantization = None
            self._adapters = None
            self._closed = True
            if isinstance(exc, Exception) and not isinstance(exc, WeightManagementError):
                raise ConstructionError(
                    f"{type(exc).__name__}: {exc}",
                    where=_exception_location(exc),
                    fix="use --weight-backend legacy",
                ) from exc
            raise

    def preflight(self, catalog: ComponentCatalog, plan: PlacementPlan) -> Preflight:
        """Resolve native sources using headers only and retain the lazy reader."""
        if self._closed or self.context is None or self.context.phase != "SEALED":
            raise LifecycleError("Loader preflight requires a live sealed structure")
        if self._preflight is not None or catalog is not self._catalog:
            raise LifecycleError("Loader preflight requires its own catalog and runs only once")
        self.context.check_violations()

        reader = NativeReader(self.ctx, self.context.trap, adapters=self._adapters)
        try:
            model = pipeline_of(catalog)
            assert self._overlay is not None
            self._overlay.expose_bases()
            host = None if plan is None else plan.host_request()
            for component, request in () if host is None else host.sharded.items():
                entry = catalog.entries.get(component)
                if entry is None:
                    raise PreflightError("thin loading requires a known component", component=component)
                if request.cold_start == "thin" and (not entry.shapes_final or entry.finalize_replaced):
                    raise PreflightError("thin loading requires final shapes without replacements", component=component)
            assert self._quantization is not None
            manifest = expected_manifest(catalog, write_groups=self._quantization.write_groups)
            views = CheckpointViews() if host is not None and host.units else None
            prepared = reader.prepare(
                model,
                catalog,
                self.context.declarations,
                _modules(model),
                manifest,
                self._quantization.content_metadata(catalog),
                unit_roots=tuple(
                    unit.roots
                    for unit in (() if plan is None else plan.units.values())
                    if unit.transport.value == "allgather"
                ),
                bounded=bool(plan is not None and plan.units),
                observe_rules=views.observe_rules if views else None,
            )
            assert self._hsdp is not None
            self._hsdp.prepare_sources(model, reader)

            identities = dict(prepared)
            for name, identity in identities.items():
                if overlays := self._overlay.content_metadata(name):
                    identities[name] = metadata_digest({"base": identity, "fixed_overlays": overlays})
            self.context.check_violations()
            if views is not None and host is not None:
                sources = views.resolve(model, reader, catalog, manifest, host, self.context.declarations)
                if sources:
                    manifest = replace(manifest, file_sources=sources)
            sharded_names = frozenset(
                name
                for unit in (() if host is None else host.units)
                if unit.backend == "sharded"
                for name in unit.tensors
                if name not in manifest.file_sources
            )
            if sharded_names - {entry.name for entry in manifest.entries}:
                raise PreflightError("unknown sharded tensor names")
            self._preflight = Preflight(manifest, identities, reader, sharded_names)
            return self._preflight
        except BaseException:
            reader.close()
            raise
        finally:
            if self._overlay is not None:
                self._overlay.restore_wrappers()

    def write(self, model: nn.Module, storage: HostStorage, transaction: LoadTransaction) -> None:
        """Bind final destinations and stream the native model's real writers once."""
        if (
            self._closed
            or self.context is None
            or self.context.phase != "SEALED"
            or self._preflight is None
            or self._catalog is None
            or self._writer is not None
        ):
            raise LifecycleError("Loader write requires successful preflight and runs only once")

        if model is not pipeline_of(self._catalog):
            raise LifecycleError("Loader write requires its own constructed model")
        self.context.set_operation("write")
        self.context.check_violations()
        assert self._overlay is not None
        self._overlay.expose_bases()
        self._writer = NativeWriter(
            self.ctx,
            self._preflight,
            model,
            self.context.declarations,
            self._quantization,
            quant_layer_bytes=self._catalog.write_transient.quant_layer_bytes,
            overlay=self._overlay,
            hsdp=self._hsdp,
        )
        self._writer.write(storage, transaction)

    def finalize(self, model: nn.Module, storage: HostStorage) -> FinalManifest:
        """Seal actual final bytes and return live canonical and alias bindings."""
        if self._closed or self.context is None or self._writer is None or model is not self._writer.model:
            raise LifecycleError("Loader finalize requires its own successful native write")
        self.context.set_operation("finalize")
        self.context.check_violations()
        return self._writer.finalize(storage)

    def close(self) -> None:
        """Idempotently close the context without destroying pipeline catalog queries."""
        self._closed = True
        writer = self._writer
        self._writer = None
        try:
            if writer is not None:
                writer.close()
        finally:
            if self._preflight is not None:
                self._preflight.reader_state.close()
            if self.context is not None:
                self.context.close()
            self._quantization = None
            self._adapters = None
            self._hsdp = None
            if self._overlay is not None:
                self._overlay.restore_wrappers()
            self._overlay = None

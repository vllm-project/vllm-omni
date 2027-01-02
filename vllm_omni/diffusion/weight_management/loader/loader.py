# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""UnifiedLoader owns structure construction and its retained read-trap lifetime.

Native/custom constructors feed typed postcheck facts into catalog assembly.
Native safetensors preflight retains lazy streams for the subsequent writer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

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
from ..interfaces import StartupContext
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
from .manifest import expected_manifest
from .reader import NativeReader, Preflight


@dataclass(frozen=True)
class ReaderPlan:
    """Placement inputs for bounded reads and ordering of collective transfers."""

    unit_roots: tuple[tuple[str, ...], ...] = ()
    bounded: bool = False
    thin_components: frozenset[str] = frozenset()
    sharded_names: frozenset[str] = frozenset()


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
        self._registry_settings_pending = False

    def _construct(self) -> nn.Module:
        """Invoke registered or custom structure constructors without placement."""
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
            facts = self._structure_facts(model)
            modules = _modules(model)
            sources, data_ids = _sources(modules, context.declarations)
            _postcheck(modules, data_ids, facts)
            context.check_violations()
            catalog = build_catalog(
                model,
                sources=sources,
                overlay_slots=facts.overlay_slots,
                dtype_violations=facts.dtype_violations,
                component_facts=facts.components,
                write_transient=facts.write_transient,
            )
            if self._registry_settings_pending:
                from vllm_omni.diffusion.registry import _configure_model

                _configure_model(model, self.ctx.od_config)
                self._registry_settings_pending = False
                context.check_violations()
            context.seal()
            self._catalog = catalog
            return model, catalog
        except BaseException as exc:
            context.__exit__(type(exc), exc, exc.__traceback__)
            self._closed = True
            if isinstance(exc, Exception) and not isinstance(exc, WeightManagementError):
                raise ConstructionError(
                    f"{type(exc).__name__}: {exc}",
                    where=_exception_location(exc),
                    fix="use --weight-backend legacy",
                ) from exc
            raise

    def preflight(self, catalog: ComponentCatalog, plan: ReaderPlan | None = None) -> Preflight:
        """Resolve native sources using headers only and retain the lazy reader."""
        if self._closed or self.context is None or self.context.phase != "SEALED":
            raise LifecycleError("Loader preflight requires a live sealed structure")
        if self._preflight is not None or catalog is not self._catalog:
            raise LifecycleError("Loader preflight requires its own catalog and runs only once")
        self.context.check_violations()

        plan = plan or ReaderPlan()
        reader = NativeReader(self.ctx, self.context.trap)
        try:
            model = pipeline_of(catalog)
            for component in plan.thin_components:
                entry = catalog.entries.get(component)
                if entry is None or not entry.shapes_final or entry.finalize_replaced:
                    raise PreflightError("thin loading requires final shapes without replacements", component=component)
            manifest = expected_manifest(catalog)
            if plan.sharded_names - {entry.name for entry in manifest.entries}:
                raise PreflightError("sharded tensor names must belong to the expected manifest")
            prepared = reader.prepare(
                model,
                catalog,
                self.context.declarations,
                _modules(model),
                manifest,
                unit_roots=plan.unit_roots,
                bounded=plan.bounded,
            )
            identities = dict(prepared)
            self.context.check_violations()
            self._preflight = Preflight(manifest, identities, reader, plan.sharded_names)
            return self._preflight
        except BaseException:
            reader.close()
            raise

    def close(self) -> None:
        """Release reader and construction resources while preserving catalog queries."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._preflight is not None:
                self._preflight.reader_state.close()
        finally:
            if self.context is not None:
                self.context.close()

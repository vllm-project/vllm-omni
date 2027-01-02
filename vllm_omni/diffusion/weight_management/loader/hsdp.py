# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loader lifecycle integration for the existing outermost-DiT HSDP mechanism."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from ..backing import FileStamp
from ..components import ComponentCatalog
from ..errors import ConstructionError, PreflightError, WriteError
from ..interfaces import StartupContext
from .catalog import _join, _resolve

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig
    from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader, _PreShardedHSDPLoadPlan
    from vllm_omni.diffusion.model_loader.host_weight_plan import HostWeightPlan, TensorBinding

    from .quant import QuantizationPlan
    from .reader import NativeReader, ResolvedFile


class HSDPPlan:
    """Keep HSDP ownership facts separate from host storage and offload policy."""

    def __init__(self, model: nn.Module, ctx: StartupContext) -> None:
        """Reuse outermost-DiT discovery without sharding or allocating device state."""
        self.ctx = ctx
        self.components: frozenset[str] = frozenset()
        self.roots: tuple[nn.Module, ...] = ()
        self.root_names: tuple[str, ...] = ()
        self.strategy = getattr(ctx.od_config, "hsdp_weight_load_strategy", "full")
        self._aliases: dict[str, str] = {}
        self.initialized_buffers: frozenset[str] = frozenset()
        self._checkpoint_plan: HostWeightPlan | None = None
        self.checkpoint_names: frozenset[str] = frozenset()
        self._load_plan: _PreShardedHSDPLoadPlan | None = None
        self._files: tuple[ResolvedFile, ...] = ()
        parallel = getattr(ctx.od_config, "parallel_config", None)
        if not getattr(parallel, "use_hsdp", False):
            return
        if self.strategy == "pre_sharded" and (
            getattr(ctx.od_config, "lora_path", None) or getattr(ctx.od_config, "quantization_config", None) is not None
        ):
            raise ConstructionError("pre_sharded HSDP does not support LoRA or quantization")
        from vllm_omni.diffusion.model_loader.diffusers_loader import ModuleDiscovery

        self.discovered = ModuleDiscovery.discover(model)
        names, roots = self.discovered.outermost_dits()
        if not roots:
            raise ConstructionError("No DiT modules discovered for HSDP sharding")
        for root in roots:
            if not getattr(root, "_hsdp_shard_conditions", None):
                raise ConstructionError(f"Model {type(root).__name__} has no _hsdp_shard_conditions defined")
        self.roots = tuple(roots)
        self.root_names = tuple(names)

    @property
    def presharded(self) -> bool:
        """Return whether this pipeline uses direct rank-slice DCP loading."""
        return bool(self.roots) and self.strategy == "pre_sharded"

    def owns_checkpoint(self, name: str) -> bool:
        """Resolve source aliases before deciding which writer owns a tensor."""
        return self.presharded and self._aliases.get(name, name) in self.checkpoint_names

    def record(self, model: nn.Module, catalog: ComponentCatalog, quantization: QuantizationPlan) -> None:
        """Mark complete component ownership under outermost DiTs before planning."""
        descendants = {id(module) for root in self.roots for module in root.modules()}
        managed = []
        for name, entry in catalog.entries.items():
            ownership = {id(_resolve(model, tensor.module)) in descendants for tensor in entry.tensors}
            if len(ownership) > 1:
                raise ConstructionError("component crosses an HSDP ownership boundary", component=name)
            if ownership == {True}:
                entry.hsdp_managed = True
                managed.append(name)
        self.components = frozenset(managed)
        self._aliases = {
            name: tensor.name
            for component in self.components
            for tensor in catalog.entries[component].tensors
            for name in (tensor.name, *tensor.aliases)
        }
        self.initialized_buffers = frozenset(
            tensor.name
            for component in self.components
            for tensor in catalog.entries[component].tensors
            if isinstance(value := _resolve(model, tensor.name), torch.Tensor)
            and not isinstance(value, nn.Parameter)
            and not value.is_meta
        )
        if self.presharded and (
            quantization.layers
            or catalog.overlay_slots
            or any(catalog.entries[name].decl.fixed_adapters for name in self.components)
        ):
            raise ConstructionError("pre_sharded HSDP does not support LoRA or quantization")
        if self.roots and quantization.layers:
            from vllm_omni.diffusion.quantization.hsdp_fp8 import _FP8_TRANSPOSED_WEIGHT_METHODS, _unwrap_quant_method

            for layer in quantization.layers:
                if not isinstance(_unwrap_quant_method(layer.method), _FP8_TRANSPOSED_WEIGHT_METHODS):
                    continue
                name = layer.name("weight")
                component = catalog.owner(name)
                if component not in self.components:
                    continue
                output = next(output for output in layer.spec.outputs if output.name == "weight")
                if not torch.empty_strided(
                    output.shape, output.stride, dtype=output.dtype, device="meta"
                ).is_contiguous():
                    entry = catalog.entries[component]
                    entry.finalize_replaced = tuple(sorted(set(entry.finalize_replaced) | {name}))
                    entry.shapes_final = False

    def _config(self) -> HSDPInferenceConfig:
        """Resolve the same HSDP configuration as the legacy orchestrator."""
        from vllm_omni.diffusion.distributed.hsdp import HSDPInferenceConfig

        parallel = self.ctx.od_config.parallel_config
        return HSDPInferenceConfig(
            enabled=True,
            hsdp_replicate_size=parallel.hsdp_replicate_size,
            hsdp_shard_size=parallel.hsdp_shard_size,
            param_dtype=self.ctx.od_config.dtype,
        )

    def prepare_sources(self, model: nn.Module, reader: NativeReader) -> None:
        """Reuse source validation with exactly the Reader's selected canonical metadata."""
        if not self.presharded:
            return
        from vllm_omni.diffusion.model_loader.host_weight_plan import build_checkpoint_binding_plan

        selected: dict[str, tuple[str, str]] = {}
        files = {}
        for stream in reader.streams:
            relevant = [
                (file, header, self._aliases[name])
                for file in stream.files
                for header in file.tensors
                if (name := _join(stream.binding, header.name)) in self._aliases
            ]
            if not relevant:
                continue
            if stream.checkpoint_adapter is not None:
                raise PreflightError("pre_sharded HSDP requires runtime-layout checkpoints without format adapters")
            if stream.binding in reader.rules:
                table, _ = reader.rules[stream.binding]
                if table.conversions or table.write_transforms or table.initializers:
                    raise PreflightError("pre_sharded HSDP does not support checkpoint transformations or initializers")
            for file, header, name in relevant:
                if file.format != "safetensors":
                    raise PreflightError("pre_sharded HSDP requires safetensors rank-slice sources", where=file.path)
                selected[name] = header.key, file.path
                files[file.path] = file
        with reader.trap.trusted():
            result = build_checkpoint_binding_plan(
                model,
                dit_modules=tuple(zip(self.root_names, self.roots)),
                sources=(),
                model_path=None,
                tensor_parallel_size=self.ctx.od_config.parallel_config.tensor_parallel_size,
                online_quantization=False,
                selected_sources=selected,
            )
        if result.plan is None:
            raise PreflightError(f"pre_sharded HSDP checkpoint planning failed: {result.fallback_reason}")
        self._checkpoint_plan = result.plan
        try:
            reader._resolution_loader()._validate_pre_sharded_hsdp_bindings(result.plan)
        except ValueError as exc:
            raise PreflightError(str(exc)) from exc
        self.checkpoint_names = frozenset(result.plan.bindings)
        unplanned = set(self._aliases.values()) - self.checkpoint_names - self.initialized_buffers
        if unplanned:
            raise PreflightError("pre_sharded HSDP has unplanned destinations", where=", ".join(sorted(unplanned)))
        required_files = {cast("TensorBinding", binding).file_path for binding in result.plan.bindings.values()}
        self._files = tuple(file for path, file in files.items() if path in required_files)

    def check_sources(self) -> None:
        """Retain the Reader's file-immutability guard when DCP owns payload access."""
        for file in self._files:
            try:
                stat = Path(file.path).stat()
            except OSError as exc:
                raise WriteError("pre_sharded checkpoint source changed", where=file.path) from exc
            if FileStamp.from_stat(stat) != file.stamp:
                raise WriteError("pre_sharded checkpoint source changed", where=file.path)

    def materialize_presharded(self, model: nn.Module, reader: NativeReader) -> None:
        """Reuse meta sharding, then allocate only local meta state through FSDP _apply hooks."""
        assert self.presharded and self._checkpoint_plan is not None
        from vllm_omni.diffusion.distributed.hsdp import _unshardable_parameters, finalize_hsdp_root, shard_hsdp_module

        resolver: DiffusersPipelineLoader = reader._resolution_loader()
        saved_buffers = {}
        for name, root in zip(self.root_names, self.roots):
            for local, buffer in root.named_buffers():
                if not buffer.is_meta:
                    backup = buffer.detach().requires_grad_(buffer.requires_grad)
                    backup.__dict__.update(buffer.__dict__)
                    saved_buffers[f"{name}.{local}"] = backup
        ignored = {id(parameter) for root in self.roots for parameter in _unshardable_parameters(root)}
        for root in self.roots:
            for path in getattr(root, "_hsdp_ignored_modules", ()):
                module = _resolve(root, path)
                if isinstance(module, nn.Module):
                    ignored.update(id(tensor) for tensor in (*module.parameters(), *module.buffers()))

        def ignored_meta(tensor: torch.Tensor) -> torch.Tensor:
            """Materialize only permanently replicated state required by existing HSDP preparation."""
            return (
                torch.empty_like(tensor, device=self.ctx.device) if tensor.is_meta and id(tensor) in ignored else tensor
            )

        def local_meta(tensor: torch.Tensor) -> torch.Tensor:
            """Leave constructor buffers intact while updating FSDP's local shard storage."""
            return torch.empty_like(tensor, device=self.ctx.device) if tensor.is_meta else tensor

        previous = torch.__future__.get_swap_module_params_on_conversion()
        try:
            torch.__future__.set_swap_module_params_on_conversion(True)
            with self.ctx.memory_pools.weights(), reader.trap.trusted():
                for root in self.roots:
                    root._apply(ignored_meta)
                plan = resolver._prepare_pre_sharded_hsdp_load(
                    model, self.discovered, self._config(), self.ctx.device, checkpoint_plan=self._checkpoint_plan
                )
                for path, backup in saved_buffers.items():
                    buffer = _resolve(model, path)
                    if isinstance(buffer, torch.Tensor) and buffer.is_meta:
                        torch.utils.swap_tensors(buffer, backup)
                for group in plan.groups:
                    shard_hsdp_module(group.module, group.context)
                for root in plan.roots:
                    finalize_hsdp_root(root.module, root.context)
                group_roots = {group.module for group in plan.groups}
                materialized: set[nn.Module] = set()
                owners = [group.module for group in plan.groups] + [root.module for root in plan.roots]
                for owner in owners:
                    for managed_module in resolver._hsdp_managed_modules_post_order(
                        owner, nested_hsdp_roots=group_roots - {owner}
                    ):
                        if managed_module not in materialized:
                            managed_module._apply(local_meta, recurse=False)
                            materialized.add(managed_module)
                self._load_plan = plan
        finally:
            torch.__future__.set_swap_module_params_on_conversion(previous)

    def read_presharded(self, model: nn.Module, reader: NativeReader) -> None:
        """Read real DCP rank slices under the writer's one synchronous coverage mode."""
        from torch.distributed.checkpoint import load as dcp_load
        from torch.distributed.checkpoint.api import CheckpointException

        from vllm_omni.diffusion.model_loader.checkpoint_load_proxy import _PlannedFilesReader

        assert self._load_plan is not None
        self.check_sources()
        resolver: DiffusersPipelineLoader = reader._resolution_loader()
        targets = resolver._get_pre_sharded_hsdp_targets(model, self._load_plan)
        states, _ = resolver._prepare_pre_sharded_checkpoint_states(self._load_plan, targets)
        files = self._load_plan.checkpoint_files()
        try:
            with reader.trap.trusted():
                for directory in sorted(states, key=str):
                    dcp_load(
                        states[directory],
                        storage_reader=_PlannedFilesReader(directory, files[directory], thread_count=1),
                        no_dist=True,
                    )
        except CheckpointException as exc:
            raise WriteError(f"pre_sharded DCP read failed: {exc}") from exc

    def finalize(self, *, quantized: bool) -> None:
        """Prepare FP8 and shard loaded CPU state inside the permanent weights pool."""
        if not self.roots or self.presharded:
            return
        from vllm_omni.diffusion.distributed.hsdp import apply_hsdp_to_model

        with self.ctx.memory_pools.weights():
            if quantized:
                from vllm_omni.diffusion.quantization.hsdp_fp8 import prepare_fp8_layers_for_fsdp

                for root in self.roots:
                    prepare_fp8_layers_for_fsdp(root)
            for root in self.roots:
                apply_hsdp_to_model(root, self._config(), target_device=self.ctx.device)

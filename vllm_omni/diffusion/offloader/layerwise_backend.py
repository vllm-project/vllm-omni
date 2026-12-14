# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate, chain
from typing import Any

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.hooks import HookRegistry, ModelHook
from vllm_omni.host_weight_runtime import MappedHostRegion
from vllm_omni.platforms import current_omni_platform

from .base import OffloadBackend, OffloadConfig, run_cleanup_steps
from .component_utils import (
    clear_encoder_layerwise_state,
    iter_streamable_dits,
    move_non_block_state_to_device,
    prepare_pipeline_components,
    set_encoder_layerwise_state,
)
from .host_registration import (
    HostRegistration,
    HostRegistrationCleanupError,
    HostRegistrationError,
    read_only_host_registration_supported,
    register_host_mappings,
)
from .plan_resolver import ResolvedComponent, resolve_offload_plan
from .shared_host_store import SharedHostBuffer, SharedHostStore
from .tensor_utils import (
    clear_block_storage,
    clear_tensor_storage,
    describe_tensor_storage,
    flatten_physical_storage,
    group_named_tensors_by_dtype,
    is_materialized_tensor,
    materialization_probe,
    module_materialization_probe,
    restore_tensor_storage,
    set_tensor_storage,
    tensor_storage_metadata,
)

logger = init_logger(__name__)


class LayerwiseOffloadHook(ModelHook):
    """Hook for layerwise (transformer-block-wise) CPU offloading.

    The hook instance retains parameters for both the current registered block
    module and those for the next block, as well as flattened CPU tensors which
    record the parameters of the current block module, so that these parameters
    could be re-materialized on device in an overlapping way.
    This hook should be registered to each of the transformer blocks in DiT
    module(s) of the target pipeline.

    Based on implementations from:
    https://github.com/sgl-project/sglang/blob/v0.5.8/python/sglang/multimodal_gen/runtime/utils/layerwise_offload.py
    """

    _HOOK_NAME = "layerwise_offload"

    def __init__(
        self,
        next_block: nn.Module,
        device: torch.device,
        stream: current_omni_platform.Stream | None = None,
        pin_memory: bool = True,
        materialization_probe_tensor: torch.Tensor | None = None,
        *,
        shared_store: SharedHostStore | None = None,
        shared_name: str | None = None,
    ):
        assert isinstance(next_block, nn.Module), "transformer block must be type `torch.nn.Module`"

        self.next_block = next_block
        self.device = device
        self.copy_stream = stream or current_omni_platform.current_stream()
        self.pin_memory = pin_memory

        # Per-block synchronization primitive: set after H2D copy completes.
        self._prefetch_done: current_omni_platform.Event | None = None

        # Backward link to the hook that is responsible for prefetching *this* block's weights
        self._prev_hook: LayerwiseOffloadHook | None = None

        self.next_block_parameters: dict[str, nn.Parameter] = {}
        self.next_block_buffers: dict[str, torch.Tensor] = {}
        self.dtype_cpu_flattened_weights: dict[torch.dtype, torch.Tensor] = {}
        self.dtype_metadata: dict[torch.dtype, list[dict[str, Any]]] = {}
        self._materialization_probe = materialization_probe_tensor

        # With a store, the next block's host copy is a mapping shared with the
        # other engines on the node (shared_host_store.py), named ``shared_name``.
        self._shared_store = shared_store if shared_name is not None else None
        self._shared_name = shared_name
        self.shared_buffers: list[SharedHostBuffer] = []

    def initialize_hook(self, module: nn.Module) -> nn.Module:
        # This all happen during the hook instance being registered to hook registry;
        # the input module is kept intact
        module = super().initialize_hook(module)

        self.block_parameters: dict[str, nn.Parameter] = dict(module.named_parameters())
        self.block_buffers: dict[str, torch.Tensor] = dict(module.named_buffers())
        if self._materialization_probe is None:
            self._materialization_probe = materialization_probe(self.block_parameters, self.block_buffers)

        self.next_block_parameters: dict[str, nn.Parameter] = dict(self.next_block.named_parameters())
        self.next_block_buffers: dict[str, torch.Tensor] = dict(self.next_block.named_buffers())

        # Pre-allocate gpu tensors in a flattened way
        self.dtype_cpu_flattened_weights, self.dtype_metadata = LayerwiseOffloadHook._to_cpu(
            self.next_block_parameters,
            self.next_block_buffers,
            self.pin_memory,
            shared_store=self._shared_store,
            shared_name=self._shared_name,
            shared_buffers=self.shared_buffers,
        )

        return module

    @staticmethod
    def _to_cpu(
        params: dict[str, nn.Parameter],
        bufs: dict[str, torch.Tensor],
        pin_memory: bool = True,
        *,
        shared_store: SharedHostStore | None = None,
        shared_name: str | None = None,
        shared_buffers: list[SharedHostBuffer] | None = None,
    ) -> tuple[dict[torch.dtype, torch.Tensor], dict[torch.dtype, list[dict[str, Any]]]]:
        """Helper method to move block parameters and buffers to CPU, flattening by dtype.

        Consolidates parameters and buffers into contiguous CPU tensors grouped by dtype
        for GPU transfers. Replaces original tensors with empty placeholders.

        With ``shared_store`` the buffer is the store's mapping for
        ``shared_name`` instead: this engine writes it only if no other engine has,
        and otherwise checks that its own loaded weights equal the stored ones.
        The mappings are appended to ``shared_buffers``.

        Returns:
            Tuple of
                flattened CPU tensors by dtype,
                metadata for reconstruction by dtype
        """
        dtype_cpu_flattened_weights: dict[torch.dtype, torch.Tensor] = {}
        # NOTE: order does matter
        dtype_metadata: dict[torch.dtype, list[dict[str, Any]]] = {}
        targets_to_offload: list[torch.Tensor] = []

        for dtype, named_weights in group_named_tensors_by_dtype(params, bufs).items():
            # total # of parameters + buffers
            specs = describe_tensor_storage(named_weights)
            total_numel = sum(spec.storage_numel for spec in specs)
            offsets = list(accumulate((spec.storage_numel for spec in specs), initial=0))[:-1]

            if shared_store is not None and shared_name is not None and total_numel:

                def fill(flat: torch.Tensor, specs=specs, offsets=offsets) -> None:
                    for spec, offset in zip(specs, offsets, strict=True):
                        flat.narrow(0, offset, spec.storage_numel).copy_(
                            flatten_physical_storage(spec.value, spec.storage_numel)
                        )

                def matches(flat: torch.Tensor, specs=specs, offsets=offsets) -> bool:
                    # Bytes, not values: NaN payloads and signed zeros must match too.
                    return all(
                        torch.equal(
                            flat.narrow(0, offset, spec.storage_numel).view(torch.uint8),
                            flatten_physical_storage(spec.value, spec.storage_numel).contiguous().view(torch.uint8),
                        )
                        for spec, offset in zip(specs, offsets, strict=True)
                    )

                shared = shared_store.acquire(shared_name, dtype, total_numel, fill=fill, matches=matches)
                if shared_buffers is not None:
                    shared_buffers.append(shared)
                cpu_tensor = shared.tensor
            else:
                cpu_tensor = torch.empty(total_numel, dtype=dtype, device="cpu", pin_memory=pin_memory)
                for spec, offset in zip(specs, offsets, strict=True):
                    cpu_tensor[offset : offset + spec.storage_numel].copy_(
                        flatten_physical_storage(spec.value, spec.storage_numel)
                    )

            for spec, offset in zip(specs, offsets, strict=True):
                dtype_metadata.setdefault(dtype, []).append(tensor_storage_metadata(spec, offset, include_device=True))
                targets_to_offload.append(spec.target)

            dtype_cpu_flattened_weights[dtype] = cpu_tensor

        # Do not mutate the module until every host master has been built.
        # Allocation/copy failures therefore leave the input module intact.
        clear_tensor_storage(targets_to_offload)

        return dtype_cpu_flattened_weights, dtype_metadata

    def privatize_shared_buffers(self) -> None:
        """Replace shared mappings with private host copies of the same bytes."""
        for shared in self.shared_buffers:
            dtype = shared.tensor.dtype
            private = torch.empty(shared.tensor.shape, dtype=dtype, device="cpu", pin_memory=self.pin_memory)
            private.copy_(shared.tensor)
            self.dtype_cpu_flattened_weights[dtype] = private
        self.shared_buffers.clear()

    @property
    def is_materialized(self) -> bool:
        """Check whether this block's parameters hold real data on device."""
        return self._materialization_probe is None or is_materialized_tensor(self._materialization_probe)

    @torch.compiler.disable
    def prefetch_layer(self, non_blocking: bool = True) -> None:
        """Copy layer weights from CPU -> GPU.

        Pre-fetch target block in an asynchronous way with compute - memory copy overlap,
        with non_blocking set to True.
        """
        self.copy_stream.wait_stream(current_omni_platform.current_stream())

        layer_params = self.next_block_parameters
        layer_bufs = self.next_block_buffers

        evt = current_omni_platform.Event()
        gpu_weights: dict[torch.dtype, torch.Tensor] = {}

        with current_omni_platform.stream(self.copy_stream):
            for dtype, cpu_weight in self.dtype_cpu_flattened_weights.items():
                gpu_weight = torch.empty(cpu_weight.shape, dtype=dtype, device=self.device)
                gpu_weight.copy_(cpu_weight, non_blocking=non_blocking)
                gpu_weights[dtype] = gpu_weight

            evt.record(self.copy_stream)

        for dtype, ordered_metadata in self.dtype_metadata.items():
            # ordered_metadata: list[dict[str, Any]]
            gpu_weight = gpu_weights[dtype]

            for metadata in ordered_metadata:
                target_name = metadata["name"]
                target_param_or_buf = (
                    layer_params[target_name] if target_name in layer_params else layer_bufs[target_name]
                )

                set_tensor_storage(
                    target_param_or_buf,
                    torch.as_strided(
                        gpu_weight[metadata["offset"] : metadata["offset"] + metadata["numel"]],
                        size=metadata["shape"],
                        stride=metadata["stride"],
                    ),
                )

        self._prefetch_done = evt

    @torch.compiler.disable
    def offload_layer(self) -> None:
        """Free GPU memory for layer by replacing tensors with empty placeholders.
        This function does not actually offload weights from GPU back to CPU.
        """
        clear_block_storage(self.block_parameters, self.block_buffers, self._prefetch_done)
        self._prefetch_done = None

    @torch.compiler.disable
    def restore_next_block(self) -> None:
        """Detach the next block from this hook's host backing store."""
        for dtype, ordered_metadata in self.dtype_metadata.items():
            flat = self.dtype_cpu_flattened_weights[dtype]
            for metadata in ordered_metadata:
                value = torch.as_strided(
                    flat[metadata["offset"] : metadata["offset"] + metadata["numel"]],
                    size=metadata["shape"],
                    stride=metadata["stride"],
                )
                target_name = metadata["name"]
                target = (
                    self.next_block_parameters[target_name]
                    if target_name in self.next_block_parameters
                    else self.next_block_buffers[target_name]
                )
                restore_tensor_storage(target, value, device=metadata["device"])

    def pre_forward(self, module: nn.Module, *args: Any, **kwargs: Any) -> tuple[tuple, dict]:
        # if the previous hook was skipped and the weights are not on device,
        # (e.g. by cache-dit block caching), ask the previous hook to
        # synchronously prefetch *this* block's weights before computation
        if not self.is_materialized and self._prev_hook is not None:
            self._prev_hook.prefetch_layer(non_blocking=False)

        self.prefetch_layer(non_blocking=True)

        return args, kwargs

    def post_forward(self, module: nn.Module, output: Any) -> Any:
        self.offload_layer()

        return output


def apply_block_hook(
    module: nn.Module,
    next_block: nn.Module,
    device: torch.device,
    stream: current_omni_platform.Stream | None = None,
    pin_memory: bool = True,
    *,
    materialization_probe_tensor: torch.Tensor | None = None,
    shared_store: SharedHostStore | None = None,
    shared_name: str | None = None,
) -> LayerwiseOffloadHook:
    registry = HookRegistry.get_or_create(module)
    hook = LayerwiseOffloadHook(
        next_block,
        device,
        stream,
        pin_memory,
        materialization_probe_tensor,
        shared_store=shared_store,
        shared_name=shared_name,
    )
    registry.register_hook(LayerwiseOffloadHook._HOOK_NAME, hook)

    return hook


def remove_block_hook(module: nn.Module) -> None:
    registry: HookRegistry | None = getattr(module, "_hook_registry", None)
    if registry is not None:
        registry.remove_hook(LayerwiseOffloadHook._HOOK_NAME)
        logger.debug("Removed offload hook from %s", module.__class__.__name__)


def _install_layerwise_hook_group(
    blocks: Sequence[nn.Module] | nn.ModuleList,
    device: torch.device,
    stream: Any,
    pin_memory: bool,
    *,
    shared_store: SharedHostStore | None = None,
    shared_group: str | None = None,
) -> list[LayerwiseOffloadHook]:
    """Install one circular hook ring and roll it back transactionally.

    With ``shared_store``, block ``i`` of the ring takes its host copy from the
    store entry ``<shared_group>/<i>``.
    """
    block_list = list(blocks)
    share = shared_store is not None and shared_group is not None
    if len(block_list) <= 1:
        raise ValueError("A layerwise hook group requires at least two blocks")

    hooks: list[LayerwiseOffloadHook] = []
    hooked_blocks: list[nn.Module] = []
    probes = {id(block): module_materialization_probe(block) for block in block_list}
    try:
        for index, (block, next_block) in enumerate(
            zip(
                chain((block_list[-1],), block_list[:-1]),
                block_list,
                strict=True,
            )
        ):
            hooks.append(
                apply_block_hook(
                    block,
                    next_block,
                    device,
                    stream,
                    pin_memory,
                    materialization_probe_tensor=probes[id(block)],
                    shared_store=shared_store if share else None,
                    shared_name=f"{shared_group}/{index}" if share else None,
                )
            )
            hooked_blocks.append(block)
    except BaseException:
        run_cleanup_steps(
            [
                *(("restoring a partially installed layerwise block", hook.restore_next_block) for hook in hooks),
                *(
                    ("removing a partially installed layerwise hook", lambda block=block: remove_block_hook(block))
                    for block in hooked_blocks
                ),
            ]
        )
        raise

    for index, hook in enumerate(hooks):
        hook._prev_hook = hooks[index - 1]
    return hooks


def enable_plan_encoder_layerwise_offload(
    component: ResolvedComponent,
    *,
    device: torch.device,
    stream: current_omni_platform.Stream,
    pin_memory: bool,
) -> bool:
    """Apply rank-local layerwise hooks to the encoder's resolved stacks."""
    module = component.module
    if getattr(module, "_omni_layerwise_enabled", False):
        return True

    block_groups = [stack.blocks for stack in component.stacks]
    if not block_groups:
        return False

    hooks: list[LayerwiseOffloadHook] = []
    hooked_blocks: list[nn.Module] = []
    try:
        for blocks in block_groups:
            group_hooks = _install_layerwise_hook_group(blocks, device, stream, pin_memory)
            hooks.extend(group_hooks)
            hooked_blocks.extend(blocks)
        if not component.on_demand:
            move_non_block_state_to_device(module, block_groups, device)
    except BaseException:
        run_cleanup_steps(
            [
                *(("restoring a partially installed encoder block", hook.restore_next_block) for hook in hooks),
                *(
                    ("removing a partially installed encoder hook", lambda block=block: remove_block_hook(block))
                    for block in hooked_blocks
                ),
            ]
        )
        raise
    set_encoder_layerwise_state(
        module,
        hooks,
        block_groups,
    )
    logger.info(
        "Enabled rank-local layerwise offload for encoder %s (%d blocks across %d stacks)",
        component.path,
        sum(len(blocks) for blocks in block_groups),
        len(block_groups),
    )
    return True


def disable_plan_encoder_layerwise_offload(
    module: nn.Module,
    *,
    restore_weights: bool = True,
) -> None:
    """Remove hooks installed by :func:`enable_plan_encoder_layerwise_offload`."""
    if not getattr(module, "_omni_layerwise_enabled", False):
        return
    hooks = getattr(module, "_omni_layerwise_hooks", [])
    block_groups = getattr(module, "_omni_layerwise_block_groups", [])
    steps = []
    if restore_weights:
        steps.extend(("restoring an encoder block", hook.restore_next_block) for hook in hooks)
    steps.extend(
        ("removing an encoder hook", lambda block=block: remove_block_hook(block))
        for blocks in block_groups
        for block in blocks
    )
    cleanup_error = run_cleanup_steps(steps)
    if cleanup_error is not None:
        raise RuntimeError("Failed to fully disable encoder layerwise offload") from cleanup_error
    clear_encoder_layerwise_state(module)


class LayerWiseOffloadBackend(OffloadBackend):
    """Layer-wise (block-level) offloading backend.

    Implements sliding window offloading where only a small number of transformer
    blocks reside on GPU at a time. Blocks are prefetched asynchronously while
    previous blocks compute, and freed after use.
    """

    def __init__(self, config: OffloadConfig, device: torch.device):
        super().__init__(config, device)

        self.copy_stream = current_omni_platform.Stream()
        self._blocks: list[list[nn.Module]] = []
        self._dit_hooks: list[LayerwiseOffloadHook] = []
        self._hooked_dit_blocks: list[nn.Module] = []
        self._encoder_modules: list[nn.Module] = []
        self._staged_components: list[nn.Module] = []
        # Device-runtime registrations of shared host mappings (shared_host_store.py).
        self._shared_registrations: list[HostRegistration] = []

    @staticmethod
    def _shared_region(shared: SharedHostBuffer) -> MappedHostRegion:
        return MappedHostRegion(
            file_name=str(shared.path), address=shared.address, length=shared.nbytes, read_only=shared.read_only
        )

    def _open_shared_store(self) -> SharedHostStore | None:
        """The deployment's shared host store, if this engine can stream from it.

        Entries are mapped read-only where the device runtime can page-lock a
        read-only mapping, and writable where it cannot: it then needs write
        access to lock the pages, although nothing writes through them. The
        chosen mode is tried on a throwaway page first, so an engine that
        cannot register shared mappings writes nothing to the store and keeps
        private copies.
        """
        store = SharedHostStore.from_env()
        if store is None or not self.config.pin_cpu_memory or self.device.type != "cuda":
            return store
        try:
            read_only = read_only_host_registration_supported(self.device)
        except HostRegistrationError:
            read_only = False
        store.writable = not read_only
        try:
            # A region carries only the address, so the page stays mapped
            # exactly as long as this reference to its buffer lives.
            probe = store.probe()
            registration = register_host_mappings(
                [self._shared_region(probe)], device=self.device, max_bytes=None, allow_writable=True
            )
        except (HostRegistrationError, OSError) as error:
            logger.warning(
                "Shared host store %s is not used: its mappings cannot be registered for direct H2D copies (%s); "
                "this engine keeps private pinned copies",
                store.root,
                error,
            )
            return None
        for message in registration.close():
            logger.warning("Releasing the shared host store probe registration failed: %s", message)
        del probe
        logger.info(
            "Layer-wise offloading uses the shared host store %s with %s mappings",
            store.root,
            "read-only" if read_only else "writable",
        )
        return store

    def _register_shared_buffers(self, hooks: Sequence[LayerwiseOffloadHook]) -> None:
        """Page-lock the shared host mappings of one hook ring for direct H2D copies.

        The mappings are shared with other engines, so they are registered
        with the device runtime instead of coming from the pinned allocator.
        Where that fails, each block falls back to a private pinned copy of
        the same bytes.
        """
        buffers = [shared for hook in hooks for shared in hook.shared_buffers]
        if not buffers:
            return
        logger.info(
            "Layer-wise offloading shares %d host buffers (%.2f GiB) with other engines: "
            "%d written by this engine, %d found in the store",
            len(buffers),
            sum(shared.nbytes for shared in buffers) / (1 << 30),
            sum(shared.created for shared in buffers),
            sum(not shared.created for shared in buffers),
        )
        if not self.config.pin_cpu_memory or self.device.type != "cuda":
            return
        try:
            registration = register_host_mappings(
                [self._shared_region(shared) for shared in buffers],
                device=self.device,
                max_bytes=None,
                allow_writable=True,
            )
        except HostRegistrationError as error:
            logger.warning(
                "Shared host buffers cannot be registered for direct H2D copies (%s); "
                "this engine keeps private pinned copies instead",
                error,
            )
            for hook in hooks:
                hook.privatize_shared_buffers()
            return
        self._shared_registrations.append(registration)
        if not buffers[0].tensor.is_pinned():
            logger.warning("Registered shared host buffers do not report as pinned; H2D copies will block")
        # Write access was only needed to lock the pages. Without it a stray
        # write faults in this engine instead of changing every engine's weights.
        writable = [shared for shared in buffers if not shared.read_only]
        try:
            for shared in writable:
                shared.write_protect()
        except OSError as error:
            logger.warning("Shared host buffers stay writable in this engine: %s", error)
        else:
            if writable:
                logger.info("Write-protected %d registered shared host buffers", len(writable))

    def _release_shared_registrations(self) -> None:
        if not self._shared_registrations:
            return
        # Copies in flight still read the mappings.
        current_omni_platform.synchronize()
        while self._shared_registrations:
            # A registration keeps the ranges it could not release. It stays in
            # the list, and the hooks keep their mappings, so a retry finds both.
            errors = self._shared_registrations[-1].close()
            if errors:
                logger.error(
                    "Unregistering shared host buffers failed; keeping their mappings for a retry: %s", errors[:3]
                )
                raise HostRegistrationCleanupError(f"failed to unregister {len(errors)} shared host buffer range(s)")
            self._shared_registrations.pop()

    def enable(self, pipeline: nn.Module) -> None:
        try:
            self._enable(pipeline)
        except BaseException:
            try:
                self.disable()
            except BaseException:
                logger.exception("LayerWiseOffloadBackend cleanup failed while handling an enable failure")
            raise

    def _enable(self, pipeline: nn.Module) -> None:
        if self.enabled:
            logger.warning("LayerWiseOffloadBackend already enabled")
            return

        resolved = resolve_offload_plan(pipeline, self.config)
        if resolved.skip_reason is not None:
            logger.warning("%s", resolved.skip_reason)
            return

        def enable_encoder_blocks(component: ResolvedComponent) -> bool:
            enabled = enable_plan_encoder_layerwise_offload(
                component,
                device=self.device,
                stream=self.copy_stream,
                pin_memory=self.config.pin_cpu_memory,
            )
            if enabled:
                # Record each successful installation immediately so a later
                # component failure can remove these hooks transactionally.
                self._encoder_modules.append(component.module)
            return enabled

        prepare_pipeline_components(
            resolved,
            device=self.device,
            staged_components=self._staged_components,
            enable_encoder_blocks=enable_encoder_blocks,
        )

        logger.info("Applying layer-wise offloading on %s", [component.path for component in resolved.dits])
        shared_store = self._open_shared_store()

        # Apply block-wise offloading hook for each of the blocks in DiT model(s)
        # Note that there might exist multiple DiT models in specific pipelines
        for component, stack in iter_streamable_dits(resolved, self.device):
            dit_module = component.module
            blocks = list(stack.blocks)

            # Place the remainder by resolved block tensor identity, just as
            # for encoders. Attribute aliases must not move streamed weights.
            move_non_block_state_to_device(dit_module, (stack.blocks,), self.device)

            block_hooks = _install_layerwise_hook_group(
                blocks,
                self.device,
                self.copy_stream,
                self.config.pin_cpu_memory,
                shared_store=shared_store,
                # Engines of one deployment resolve the same component paths.
                shared_group=f"{component.path}:{'+'.join(stack.attrs)}",
            )
            self._dit_hooks.extend(block_hooks)
            self._hooked_dit_blocks.extend(blocks)
            self._register_shared_buffers(block_hooks)

            # The last block owns block zero's host backing. Materialize block
            # zero once; later denoising iterations prefetch it from the ring.
            block_hooks[0].prefetch_layer(non_blocking=False)

            logger.info(f"Layer-wise offloading enabled on {len(blocks)} layers (blocks)")

            # Track hooked blocks for cleanup
            self._blocks.append(blocks)

        self.enabled = bool(self._blocks or self._encoder_modules or self._staged_components)

    def _disable(self, *, restore_weights: bool) -> None:
        if not self.enabled and not (
            self._dit_hooks or self._hooked_dit_blocks or self._encoder_modules or self._staged_components
        ):
            return

        steps = []
        if restore_weights:
            steps.extend(("restoring a DiT block", hook.restore_next_block) for hook in self._dit_hooks)
        steps.extend(
            ("removing a DiT block hook", lambda block=block: remove_block_hook(block))
            for block in self._hooked_dit_blocks
        )
        steps.extend(
            (
                "disabling encoder layerwise offload",
                lambda module=module: disable_plan_encoder_layerwise_offload(
                    module,
                    restore_weights=restore_weights,
                ),
            )
            for module in self._encoder_modules
        )
        cleanup_error = run_cleanup_steps(steps)
        if cleanup_error is not None:
            # Keep every host-master reference so a transient teardown error
            # can be retried without losing weights behind placeholders.
            raise RuntimeError("Failed to fully disable layerwise offload") from cleanup_error
        self._release_shared_registrations()
        self._blocks.clear()
        self._dit_hooks.clear()
        self._hooked_dit_blocks.clear()
        self._encoder_modules.clear()
        self._staged_components.clear()
        self.enabled = False
        logger.info("Layer-wise offloading disabled")

    def disable(self) -> None:
        self._disable(restore_weights=True)

    def shutdown(self) -> None:
        # Restoring every block copies the whole DiT back onto the device, which
        # only matters for a later ``enable`` and can outlast the executor's
        # shutdown grace period.
        self._disable(restore_weights=False)

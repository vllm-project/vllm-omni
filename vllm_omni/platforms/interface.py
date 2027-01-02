# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.nn as nn
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor
from vllm.logger import init_logger
from vllm.platforms import Platform
from vllm.platforms.interface import PlatformEnum
from vllm.utils.torch_utils import is_torch_equal_or_newer

logger = init_logger(__name__)
_UNSET_ATTN_BACKEND: Any = object()


class RingKVComm(Protocol):
    """The per-step K/V transport the ring attention loop drives (``RingComm`` and platform relays).

    Each step calls ``send_recv(k)``, ``send_recv(v)``, ``commit()``, runs attention, then ``wait()``.
    """

    rank: int
    world_size: int

    def send_recv(self, to_send: torch.Tensor) -> torch.Tensor: ...

    def commit(self) -> None: ...

    def wait(self) -> None: ...


_gc_pause_lock = threading.Lock()
_gc_pause_depth = 0
_gc_was_enabled = False


@contextmanager
def pause_gc_during_capture() -> Iterator[None]:
    """Keep automatic garbage collection out of a device-graph capture.

    torch no longer collects before capture by default, so a dead reference
    cycle can still own captured graphs. If an automatic collection frees one
    mid-capture, destroying it invalidates the capture. The garbage is
    collected after capture instead.

    A process-wide counter under a lock keeps automatic GC disabled across
    nested or concurrent captures until the last capture finishes.
    """
    global _gc_pause_depth, _gc_was_enabled
    with _gc_pause_lock:
        if _gc_pause_depth == 0:
            _gc_was_enabled = gc.isenabled()
        gc.disable()
        _gc_pause_depth += 1
    try:
        yield
    finally:
        with _gc_pause_lock:
            _gc_pause_depth -= 1
            if _gc_pause_depth == 0:
                should_enable = _gc_was_enabled
                _gc_was_enabled = False
                if should_enable:
                    gc.enable()


if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector


def supports_xpu_graph() -> bool:
    """Whether the installed torch ships ``torch.xpu`` graph capture.

    Local copy of ``vllm.utils.torch_utils.supports_xpu_graph``, removed in vLLM 0.35.
    """
    return is_torch_equal_or_newer("2.11.0.dev")


class OmniPlatformEnum(Enum):
    """Enum for supported Omni platforms."""

    CUDA = "cuda"
    ROCM = "rocm"
    NPU = "npu"
    XPU = "xpu"
    MUSA = "musa"
    OOT = "oot"
    CPU = "cpu"
    UNSPECIFIED = "unspecified"


class OmniPlatform(Platform):
    """
    Abstract base class for vllm-omni Platform.

    Inherits from vLLM's Platform and adds Omni-specific interfaces.
    This gives OmniPlatform all vLLM Platform capabilities plus
    Omni-specific methods.
    """

    _omni_enum: OmniPlatformEnum

    def is_npu(self) -> bool:
        return self._omni_enum == OmniPlatformEnum.NPU

    def is_xpu(self) -> bool:
        return self._omni_enum == OmniPlatformEnum.XPU

    def is_cuda(self) -> bool:
        return self._omni_enum == OmniPlatformEnum.CUDA

    @classmethod
    def is_ppu(cls) -> bool:
        return False

    def is_rocm(self) -> bool:
        return self._omni_enum == OmniPlatformEnum.ROCM

    def is_musa(self) -> bool:
        return self._omni_enum == OmniPlatformEnum.MUSA

    def is_out_of_tree(self) -> bool:
        return self._omni_enum == OmniPlatformEnum.OOT

    @classmethod
    def get_platform_name(cls) -> str:
        """Return the stable lowercase identifier for this Omni platform."""
        return cls._omni_enum.value

    @classmethod
    def prepare_model_quant_config(cls, quant_config, *, model_config=None):
        """Adapt the stage quantization configuration before constructing its layers."""
        return quant_config

    @classmethod
    def resolve_expert_quant_config(cls, quant_config, prefix: str):
        return quant_config

    @classmethod
    def prepare_stage_engine(cls) -> None:
        """Install platform runtime compatibility before constructing a stage engine."""
        return None

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        raise NotImplementedError

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        raise NotImplementedError

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        raise NotImplementedError

    @classmethod
    def get_shared_memory_connector_cls(cls) -> "type[SharedMemoryConnector]":
        """Select OS storage adaptation while retaining the SHM lifecycle."""
        from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

        return SharedMemoryConnector

    @classmethod
    def validate_diffusion_moe_local_weights(cls, *, activation: str) -> None:
        """Check support for pre-routed local experts without constructing a runner."""
        raise ValueError("The selected diffusion MoE backend does not support pre-routed local weights")

    @classmethod
    def create_diffusion_fused_moe(cls, **kwargs: Any) -> nn.Module | None:
        """Return a platform runner, or use the upstream diffusion adapter."""
        return None

    @classmethod
    def prepare_diffusion_op_runtime(cls, op_name: str, **kwargs: Any) -> None:
        return None

    @classmethod
    def apply_diffusion_model_patches(cls, model: nn.Module, od_config: "OmniDiffusionConfig") -> None:
        """Apply platform-specific rewrites after common model initialization."""
        return None

    @classmethod
    def register_additional_diffusion_fused_moe_hooks(cls, moe_runner: Any) -> None:
        # One-shot lazy kernel initialisation on the first forward (no-op unless
        # the runner exposes an uninitialised quant_method). Mirrors the prior
        # wrapper behaviour exactly, just bound to the runner module.
        init_handle: Any = None

        def _kernel_init_pre_hook(module: Any, args: Any, kwargs: Any) -> None:
            nonlocal init_handle
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None and getattr(quant_method, "moe_kernel", None) is None:
                quant_method.process_weights_after_loading(module)
            if init_handle is not None:
                init_handle.remove()

        init_handle = moe_runner.register_forward_pre_hook(
            _kernel_init_pre_hook,
            with_kwargs=True,
        )

    @classmethod
    def reset_diffusion_fused_moe_forward_context(cls) -> None:
        return None

    @classmethod
    def get_diffusion_packed_modules_mapping(
        cls,
        model_class: type[nn.Module],
    ) -> dict[str, list[str]] | None:
        return None

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        """Get the diffusion attention backend class path for this platform.

        This method selects the appropriate attention backend for diffusion
        models based on platform capabilities and user preferences.

        Args:
            selected_backend: User-selected backend name (e.g., "FLASH_ATTN",
                "TORCH_SDPA", "SAGE_ATTN"). If None, uses platform default.
            head_size: Attention head size.
            allow_trtllm_default: Whether TRTLLM may be chosen as the default.

        Returns:
            Fully qualified class path of the selected backend.
        """
        raise NotImplementedError

    @classmethod
    def resolve_diffusion_attn_backend(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = True,
        *,
        method: str = "dense",
        implementation: str = "auto",
    ) -> str:
        """Resolve a provider for the requested execution method.

        Dense requests retain each platform's existing selection policy. Sparse
        requests use the adapter's selection checks, never dense-kernel support
        checks. Actual sparse tensor support remains request-preparation work.
        Platforms may override this entry point for method-specific policy.
        """
        if method == "dense":
            return cls.get_diffusion_attn_backend_cls(
                selected_backend=selected_backend,
                head_size=head_size,
                allow_trtllm_default=allow_trtllm_default,
            )
        if method != "block_sparse":
            raise ValueError(f"Unknown diffusion attention method: {method}")
        if selected_backend is None:
            raise ValueError("block_sparse requires an explicit backend")
        if cls._omni_enum not in (OmniPlatformEnum.CUDA, OmniPlatformEnum.XPU):
            raise ValueError(f"block_sparse requires CUDA or XPU; current platform is {cls._omni_enum.value}")

        from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum

        backend = DiffusionAttentionBackendEnum[selected_backend.upper()]
        adapter_cls = backend.get_class().get_block_sparse_adapter()
        if adapter_cls is None:
            raise ValueError(f"{backend.name}: no adapter for the shared block selection")
        adapter_platforms = getattr(adapter_cls, "supported_platforms", ("cuda",))
        if cls._omni_enum.value not in adapter_platforms:
            raise ValueError(
                f"{backend.name}: the shared block-sparse adapter supports {', '.join(adapter_platforms)} only, "
                f"but the current platform is {cls._omni_enum.value}"
            )
        adapter_cls.validate_selection(implementation, head_size)
        return backend.get_path()

    @classmethod
    def validate_diffusion_attn_backend(cls, selected_backend: str) -> None:
        """Reject an explicitly selected backend this platform cannot run.

        Platforms call this from ``get_diffusion_attn_backend_cls`` so that a
        backend restricted to other hardware, or one whose kernel package is
        missing, fails during resolution rather than at the first forward.
        """
        from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum

        backend_upper = selected_backend.upper()
        backend_cls = DiffusionAttentionBackendEnum[backend_upper].get_class()

        supported = backend_cls.supported_platforms
        platform = cls._omni_enum.value
        out_of_tree = cls._omni_enum == OmniPlatformEnum.OOT
        if supported is not None and platform not in supported:
            suggestion = "TORCH_SDPA" if out_of_tree else "FLASH_ATTN or TORCH_SDPA"
            raise ValueError(
                f"The {backend_upper} diffusion attention backend runs on {', '.join(supported)} only, "
                f"but the current platform is {platform}. Select a backend supported here, "
                f"such as {suggestion}."
            )
        if out_of_tree:
            from vllm_omni.diffusion.attention.backends.abstract import AttentionImpl

            # Out-of-tree platforms dispatch to forward_oot, which only some
            # implementations provide; reject the others before the first forward.
            if backend_cls.get_impl_cls().forward_oot is AttentionImpl.forward_oot:
                raise ValueError(
                    f"The {backend_upper} diffusion attention backend does not implement forward_oot, "
                    "so it cannot run on out-of-tree platforms. Select a backend that does, such as TORCH_SDPA."
                )
        backend_cls.validate_available()

    @classmethod
    def supports_diffusion_dense_flash_attention(cls) -> bool:
        """Whether the platform's dense ``FLASH_ATTN`` dependencies exist."""

        return True

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        """Check if the platform supports torch.compile with inductor backend."""
        raise NotImplementedError

    @classmethod
    def get_attn_backend_impl_path(cls, backend_name: str) -> str | None:
        """Class path of this platform's implementation of diffusion attention backend ``backend_name``.

        ``DiffusionAttentionBackendEnum.get_path`` consults it after user overrides
        (``register_diffusion_backend``) and before the enum's default path, so a platform can serve a
        backend name (e.g. ``SAGE_ATTN_3``) with its own kernels. None keeps the default class.
        """
        del backend_name
        return None

    @classmethod
    def supports_ring_attention_backend(cls, backend_name: str) -> bool:
        """Whether a local-only attention backend preference (e.g. ``sage_attn``) has a ring kernel here.

        False keeps the generic rule: such a preference raises if explicit, else runs the SDPA ring.
        Evaluated inside compiled transformer blocks, so overrides must be constant for a process.
        """
        del backend_name
        return False

    @classmethod
    def get_ring_attention_impl(
        cls,
        key: torch.Tensor,
        attn_metadata: object | None,
        sp_group: object,
        layer_idx: int | None = None,
    ) -> Callable[..., torch.Tensor] | None:
        """A platform ring-attention kernel for this call, or None for the generic ring selection.

        The callable takes ``(query, key, value, *, softmax_scale, causal, group)`` and returns the
        attention output.
        """
        return None

    @classmethod
    def supports_padded_ring_attention(cls) -> bool:
        """Whether the platform ring kernel takes per-rank valid K/V lengths for padded SP shards.

        True lets sequence parallelism pad a sequence that does not divide the ring degree; False keeps
        such sequences an error under ring attention.
        """
        return False

    @classmethod
    def get_ring_kv_comm(cls, group: torch.distributed.ProcessGroup | None) -> RingKVComm | None:
        """A platform K/V transport for the ring loop (the ``RingComm`` interface), or None for ``RingComm``."""
        del group
        return None

    @classmethod
    def release_ring_kv_comms(cls) -> None:
        """Release every transport ``get_ring_kv_comm`` created. Collective: every rank calls it at teardown."""
        return None

    @classmethod
    def eager_device_communicator_init(cls) -> bool:
        """Whether workers create every multi-rank group's device communicator at startup.

        False keeps the backend's lazy creation at a group's first collective.
        """
        return False

    @classmethod
    def supports_talker_mtp_graph_capture(cls) -> bool:
        """Whether a model may capture its dedicated talker MTP graph."""
        return True

    @classmethod
    def supports_encoder_graph_capture(
        cls,
        attn_backend: Any = _UNSET_ATTN_BACKEND,
        *,
        modality: str | None = None,
    ) -> bool:
        """Whether the platform supports multimodal encoder graph capture/compilation.

        Default preserves CUDA/ROCm behavior: when an encoder attention backend
        is supplied, requires a varlen-capable FlashAttention or Triton backend;
        otherwise returns ``True``. Out-of-tree platforms (such as TPU routing
        ``TORCH_SDPA`` via ``CustomOp.register_oot``) can override this method.
        """
        del modality
        if attn_backend is _UNSET_ATTN_BACKEND:
            return True
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        return attn_backend in (
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
        )

    @classmethod
    def has_flash_attn_package(cls) -> bool:
        """Check if a Flash Attention package is available and usable on this platform."""
        return False

    @classmethod
    def get_vae_tile_backend_cls(cls) -> type | None:
        """Return a platform backend lazily. Other platforms can still batch in eager mode."""
        return None

    @classmethod
    def get_diffusion_worker_cls(cls) -> str:
        """Get the diffusion worker class path for this platform.

        Returns a fully qualified class path string that will be resolved
        and instantiated by WorkerWrapperBase. The class must be compatible
        with the DiffusionWorker interface.
        """
        return "vllm_omni.diffusion.worker.diffusion_worker.DiffusionWorker"

    @classmethod
    def get_diffusion_model_runner_cls(cls) -> str:
        """Get the diffusion model runner class path for this platform.

        Returns a fully qualified class path string. The class must be
        compatible with the DiffusionModelRunner interface.
        """
        return "vllm_omni.diffusion.worker.diffusion_model_runner.DiffusionModelRunner"

    @classmethod
    def get_diffusion_kv_block_tables_cls(cls) -> type:
        """Return the platform's native paged-KV BlockTables implementation."""
        from vllm.v1.worker.gpu.block_table import BlockTables

        return BlockTables

    @classmethod
    def build_diffusion_kv_attn_metadata(cls, **kwargs: Any) -> dict[str, Any]:
        """Build native attention metadata for the diffusion paged path.

        This default is the GPU/common path and uses vLLM's builder. NPU
        overrides it to build Ascend attention metadata without making the
        shared diffusion adapter import ``vllm_ascend``. ``seq_lens_cpu`` is an
        adapter-only convenience value and is removed before calling the
        upstream builder.
        """
        from vllm.v1.worker.gpu.attn_utils import build_attn_metadata

        kwargs.pop("seq_lens_cpu", None)
        return build_attn_metadata(**kwargs)

    @classmethod
    def get_diffusion_paged_kv_attn_backend(cls, attn_backend: type, *, ulysses_degree: int) -> type:
        """Specialize a native paged backend for diffusion execution."""

        del ulysses_degree
        return attn_backend

    @classmethod
    def requires_diffusion_paged_kv_prewrite(cls) -> bool:
        """Whether paged attention must write K/V before native execution.

        The default GPU path keeps cache-update ownership in its native
        attention call. Ascend overrides this because piecewise FIA should
        write the complete K/V span once, then read it from cache for every
        segment.
        """

        return False

    @classmethod
    def init_diffusion_worker_vllm_config(
        cls,
        vllm_config: Any,
    ) -> None:
        """Initialize platform-specific state for diffusion worker VllmConfig."""
        return None

    @classmethod
    def configure_diffusion_vllm_config(
        cls,
        vllm_config: Any,
        od_config: Any,
    ) -> None:
        """Apply platform-specific native cache geometry for diffusion."""
        return None

    @classmethod
    def init_diffusion_model_runner_runtime(
        cls,
        vllm_config: Any,
        od_config: Any,
        device: torch.device,
    ) -> None:
        """Initialize platform-specific runtime state for diffusion model runners."""
        return None

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        raise NotImplementedError

    @classmethod
    def get_api_process_torch_device(cls, local_rank: int | None = None) -> torch.device:
        """Return the torch device for encoders running in API/input-processor processes.

        Defaults to ``get_torch_device(local_rank)`` so GPU platforms keep
        their existing behavior. Platforms where non-worker processes must not
        claim an accelerator (such as TPU) override this to return CPU.
        """
        return cls.get_torch_device(local_rank)

    @classmethod
    def get_device_count(cls) -> int:
        raise NotImplementedError

    @classmethod
    def get_device_version(cls) -> str | None:
        raise NotImplementedError

    @classmethod
    def synchronize(cls) -> None:
        raise NotImplementedError

    # ── Async diffusion output: cross-stream sync ──

    @classmethod
    def record_device_event(cls) -> torch.Event | None:
        """Record a device event on the default stream to mark tensor readiness.

        The async diffusion output consumer waits on this event with
        ``torch.Stream.wait_event`` before its side-stream D2H copies, so the
        event must be recorded on the compute stream *after* the forward has
        enqueued its work -- not preceded by a host-side synchronize, which
        blocks the worker's event loop for the whole device tail without
        ordering any other stream.

        Deliberately a device-agnostic ``torch.Event`` rather than a
        backend-native one: ``wait_event`` silently drops the dependency for a
        native event (``torch.xpu.Event``, ``torch.npu.Event``) instead of
        enqueuing it, leaving the D2H copy racing the still-running forward.
        ``torch.Event`` dispatches through the accelerator hooks and stays
        cross-stream compatible, so this one implementation serves CUDA, ROCm,
        XPU, MUSA and NPU.

        Returns ``None`` when no accelerator is available or the record fails,
        which is the safe no-op the callers already handle.
        """
        if not torch.accelerator.is_available():
            return None
        try:
            event = torch.Event()
            event.record()
            return event
        except Exception:
            # vLLM's Platform subclasses carry a class-level ``device_name``
            # ("cuda", "rocm", "xpu", ...); the base class has only the
            # annotation, hence the fallback to the class name.
            logger.warning(
                "Failed to record device event for cross-stream sync on %s",
                getattr(cls, "device_name", None) or cls.__name__,
            )
            return None

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        raise NotImplementedError

    @classmethod
    def get_device_memory(cls, device: torch.device | None = None) -> tuple[int, int]:
        raise NotImplementedError

    @classmethod
    def memory_reserved(cls, device: torch.device | int | None = None) -> int:
        """Bytes reserved by this process's caching allocator on ``device``.

        Device-wide ``get_device_memory`` counts every process; this is the
        portable equivalent of ``torch.cuda.memory_reserved``.
        """
        return 0

    @classmethod
    def create_autocast_context(
        cls,
        *,
        device_type: str,
        dtype: torch.dtype,
        enabled: bool = True,
    ):
        if not enabled:
            return nullcontext()

        try:
            return torch.autocast(device_type=device_type, dtype=dtype, enabled=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            logger.warning("autocast unavailable for device_type=%s dtype=%s: %s", device_type, dtype, exc)
            return nullcontext()

    @classmethod
    def supports_cpu_offload(cls) -> bool:
        return True

    @classmethod
    def supports_float64(cls) -> bool:
        return True

    @classmethod
    def supports_device_tensor_ipc(cls) -> bool:
        """Whether small device tensors may be pickled inline across the diffusion
        IPC queue with their device intact. Platforms that return False have them
        moved to CPU before pickling."""
        return True

    @classmethod
    def supports_signal_window_ops(cls) -> bool:
        """Whether the device implements the window/sinc kernels (torch.kaiser_window,
        torch.sinc) used to build audio resampling filters. Platforms that return
        False build those modules/filters on CPU and move them to the device."""
        return True

    @classmethod
    def set_device_control_env_var(cls, devices: str | int | None) -> None:
        import os

        os.environ[cls.device_control_env_var] = "" if devices is None else str(devices)

    @classmethod
    def unset_device_control_env_var(cls) -> None:
        import os

        os.environ.pop(cls.device_control_env_var, None)

    @classmethod
    def get_profiler_cls(cls) -> str:
        """Get the profiler class for this platform.

        Returns:
            Fully qualified class path of the profiler.
            Default returns the base OmniTorchProfilerWrapper.
        """
        return "vllm_omni.profiler.omni_torch_profiler.OmniTorchProfilerWrapper"

    @classmethod
    def get_graph_wrapper_cls(cls) -> type:
        """Return the platform's full-graph wrapper class.

        Defaults to vLLM's CUDAGraphWrapper; NPU overrides with ACLGraphWrapper.
        """
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        return CUDAGraphWrapper

    @classmethod
    def get_graphed_forward_cls(cls) -> type:
        """Return the capture-and-replay class for keyword-only module forwards.

        Defaults to the CUDA ``GraphedForward``, which stays eager off CUDA; XPU
        overrides with ``XPUGraphedForward``.
        """
        from vllm_omni.diffusion.cuda_graph import GraphedForward

        return GraphedForward

    def capture_graph(
        self, capture: Callable[[], None], generators: Sequence[torch.Generator] = ()
    ) -> torch.cuda.CUDAGraph | None:
        """Capture ``capture`` into a model-owned device graph.

        Returns ``None`` when the platform cannot capture; ``replay_graph`` then
        runs the eager callable on the same static buffers instead.
        """
        from vllm.platforms import current_platform

        if not self.is_cuda_alike():
            return None
        graph = torch.cuda.CUDAGraph()
        for generator in generators:
            graph.register_generator_state(generator)
        # Share vLLM's pool, which is cached per platform class, with the runner's graphs.
        with (
            pause_gc_during_capture(),
            torch.cuda.graph(graph, pool=current_platform.get_global_graph_pool(), capture_error_mode="thread_local"),
        ):
            capture()
        return graph

    @classmethod
    def replay_graph(cls, graph: torch.cuda.CUDAGraph | None, eager: Callable[[], None]) -> None:
        if graph is None:
            eager()
            return
        graph.replay()

    def is_graph_capturing(self) -> bool:
        """Whether a device graph is recording on the current stream.

        Host synchronization (``synchronize()``, ``.item()``) is illegal while
        capturing, so callers that would otherwise sync check this first.
        """
        return self.is_cuda_alike() and torch.cuda.is_current_stream_capturing()

    @classmethod
    def set_forward_context(
        cls,
        attn_metadata: Any,
        vllm_config: VllmConfig,
        *,
        cudagraph_runtime_mode: CUDAGraphMode,
        batch_descriptor: BatchDescriptor,
    ):
        """Platform-neutral wrapper around the device's set_forward_context.

        Defaults to vLLM's ``set_forward_context``; NPU overrides to dispatch
        to ``set_ascend_forward_context`` (renaming ``cudagraph_runtime_mode``
        to ``aclgraph_runtime_mode``).
        """
        from vllm.forward_context import set_forward_context

        return set_forward_context(
            attn_metadata,
            vllm_config,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            batch_descriptor=batch_descriptor,
        )


class UnspecifiedOmniPlatform(OmniPlatform):
    _omni_enum = OmniPlatformEnum.UNSPECIFIED
    _enum = PlatformEnum.UNSPECIFIED
    device_type = "cpu"

    @classmethod
    def empty_cache(cls) -> None:
        """CPU execution has no accelerator allocator cache to release."""

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        return torch.device("cpu")

    @classmethod
    def get_device_count(cls) -> int:
        return 0

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return False

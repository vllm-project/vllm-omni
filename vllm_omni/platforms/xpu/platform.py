# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from collections.abc import Callable, Sequence
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.kernel import IrOpPriorityConfig
from vllm.logger import init_logger
from vllm.platforms.xpu import XPUPlatform

from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum, RingKVComm, pause_gc_during_capture
from vllm_omni.platforms.xpu import utils as xpu_utils
from vllm_omni.platforms.xpu.patch import apply_patches
from vllm_omni.platforms.xpu.utils import supports_xpu_graph

logger = init_logger(__name__)


class XPUOmniPlatform(OmniPlatform, XPUPlatform):
    """XPU/Intel GPU implementation of OmniPlatform.

    Inherits all XPU-specific implementations from vLLM's XPUPlatform,
    and adds Omni-specific interfaces from OmniPlatform.
    """

    _omni_enum = OmniPlatformEnum.XPU

    def __init__(self):
        super().__init__()
        apply_patches()

    @classmethod
    def get_vae_tile_backend_cls(cls) -> type:
        from vllm_omni.platforms.xpu.vae_tile_backend import XpuVaeTileBackend

        return XpuVaeTileBackend

    @classmethod
    def get_omni_ar_worker_cls(cls) -> str:
        return "vllm_omni.platforms.xpu.worker.xpu_ar_worker.XPUARWorker"

    @classmethod
    def get_omni_generation_worker_cls(cls) -> str:
        return "vllm_omni.platforms.xpu.worker.xpu_generation_worker.XPUGenerationWorker"

    @classmethod
    def get_diffusion_attn_backend_cls(
        cls,
        selected_backend: str | None,
        head_size: int,
        allow_trtllm_default: bool = False,
    ) -> str:
        # XPU has no TRTLLM backend; arg accepted for signature parity but unused.
        compute_capability = torch.xpu.get_device_capability()
        # Intel Max 1100 and 1550 will not support flash_attn currently
        flash_attn_supported = compute_capability["architecture"] not in [13136561920]

        if selected_backend is not None:
            backend_upper = selected_backend.upper()
            cls.validate_diffusion_attn_backend(backend_upper)
            if backend_upper in ("FLASH_ATTN_HUB", "FLASH_ATTN_3_HUB"):
                logger.warning(
                    "HuggingFace kernels-backed FlashAttention is "
                    "not supported on XPU. Falling back to local "
                    "FLASH_ATTN."
                )
                backend_upper = "FLASH_ATTN"

            backend = DiffusionAttentionBackendEnum[backend_upper]
            logger.debug("Using diffusion attention backend '%s'", backend_upper)
            return backend.get_path()

        if flash_attn_supported:
            logger.debug("Defaulting to diffusion attention backend FLASH_ATTN")
            return DiffusionAttentionBackendEnum.FLASH_ATTN.get_path()

        logger.debug("Defaulting to diffusion attention backend SDPA")
        return DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()

    @classmethod
    def supports_torch_inductor(cls) -> bool:
        return True

    # Backend names served by the Intel XPU kernels in vllm_omni/platforms/xpu/attention (deepklox on
    # Xe3P; the SAGE_ATTN class falls back to auto-round-lib elsewhere).
    _ATTN_BACKEND_IMPLS = {
        "SAGE_ATTN": "vllm_omni.platforms.xpu.attention.sage_attn.XPUSageAttentionBackend",
        "SAGE_ATTN_3": "vllm_omni.platforms.xpu.attention.sage_attn3.XPUSageAttention3Backend",
    }

    @classmethod
    def get_attn_backend_impl_path(cls, backend_name: str) -> str | None:
        return cls._ATTN_BACKEND_IMPLS.get(backend_name)

    @classmethod
    def supports_ring_attention_backend(cls, backend_name: str) -> bool:
        # The DeepSymm / deepklox ring kernels serve the Sage preferences, on Xe3P only; Xe2 (BMG)
        # and older keep the generic rule (SDPA ring).
        return backend_name in ("sage_attn", "sage_attn_3") and xpu_utils.is_xe3p()

    @classmethod
    def ring_attention_layer_idx(cls, layer_idx: int | None) -> int | None:
        # The XPU ring selector reads the index only to test membership in SAGE_ATTN_FORCE_SDPA_BLOCKS. Hand
        # every forced block the same representative index (the smallest forced block) and every other block
        # None: the traced selector then has two variants, not one graph per block (recompile_limit).
        from vllm_omni.platforms.xpu.attention.precision import forced_blocks, sage_attn_precision

        blocks = forced_blocks()
        if layer_idx is None or layer_idx not in blocks:
            return None
        # Logged here, at construction: a log call in the traced ring selector would graph-break it.
        logger.info_once(
            "Under ring attention, blocks %s run at %s (SAGE_ATTN_FORCE_SDPA_BLOCKS).",
            ",".join(map(str, sorted(blocks))),
            sage_attn_precision().forced_blocks,
        )
        return min(blocks)

    @classmethod
    def get_ring_attention_impl(cls, key, attn_metadata, sp_group, layer_idx=None):
        from vllm_omni.platforms.xpu.attention.ring.select import get_xpu_ring_attention_impl

        return get_xpu_ring_attention_impl(key, attn_metadata, sp_group, layer_idx)

    @classmethod
    def supports_padded_ring_attention(cls) -> bool:
        # The DeepSymm IPC ring takes per-rank valid K/V lengths (Xe3P only).
        from vllm_omni.platforms.xpu.attention.ring.probes import HAS_DEEPSYMM_RING_ATTN

        return HAS_DEEPSYMM_RING_ATTN and xpu_utils.is_xe3p()

    @classmethod
    def get_ring_kv_comm(cls, group: torch.distributed.ProcessGroup | None) -> RingKVComm | None:
        # DeepSymm's copy-engine relay, selected by VLLM_OMNI_RING_COMM_TRANSPORT (default xccl: None).
        from vllm_omni.platforms.xpu.distributed.ring_pull_comm import get_ring_pull_comm

        return get_ring_pull_comm(group)

    @classmethod
    def release_ring_kv_comms(cls) -> None:
        # Only if a relay could exist: never import deep_symm at teardown.
        ring_pull_comm = sys.modules.get("vllm_omni.platforms.xpu.distributed.ring_pull_comm")
        if ring_pull_comm is not None:
            ring_pull_comm.release_all()

    @classmethod
    def eager_device_communicator_init(cls) -> bool:
        # ProcessGroupXCCL builds a group's oneCCL communicator at its first collective. With CFG
        # parallel that is mid-request, after the DeepSymm IPC rings exist, and has hung in oneCCL's
        # coll_init with every GPU idle (see warmup_device_communicators), so create them at startup.
        return True

    @classmethod
    def get_inductor_compile_options(cls) -> dict[str, Any]:
        # Inductor autotunes each pointwise kernel once per rank, at the first
        # (warm-up) shape. On Intel XPU the candidates often time within the
        # noise floor there, so each rank picks a different config, and at the
        # real shape the slow picks run 2-4x slower; in a multi-card run the
        # slowest rank sets the step time. Without autotuning inductor uses its
        # size heuristic: one config, the same on every rank and run. Only block
        # size / num_warps change, not the per-element math. Caller options win
        # on the same key, so a model can still turn autotuning back on.
        return {"triton.autotune_pointwise": False}

    @classmethod
    def get_default_stage_config_path(cls) -> str:
        return "vllm_omni/platforms/xpu/stage_configs"

    @classmethod
    def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
        if local_rank is None:
            return torch.device("xpu")
        return torch.device("xpu", local_rank)

    @classmethod
    def get_device_count(cls) -> int:
        return torch.xpu.device_count()

    @classmethod
    def get_device_version(cls) -> str | None:
        # XPU does not have a version string like CUDA
        return None

    @classmethod
    def synchronize(cls) -> None:
        torch.xpu.synchronize()

    def capture_graph(
        self, capture: Callable[[], None], generators: Sequence[torch.Generator] = ()
    ) -> torch.xpu.XPUGraph | None:
        # torch.xpu.graph has no capture_error_mode. Each graph also gets a
        # private pool: on torch 2.14+xpu, capturing into a shared pool after
        # another graph in it was freed hits an XPUCachingAllocator assert.
        if not supports_xpu_graph():
            return None
        graph = torch.xpu.XPUGraph()
        for generator in generators:
            graph.register_generator_state(generator)
        with pause_gc_during_capture(), torch.xpu.graph(graph):
            capture()
        return graph

    @classmethod
    def is_graph_capturing(cls) -> bool:
        return supports_xpu_graph() and torch.xpu.is_current_stream_capturing()

    @classmethod
    def get_graphed_forward_cls(cls) -> type:
        from vllm_omni.diffusion.xpu_graph import XPUGraphedForward

        return XPUGraphedForward

    @classmethod
    def get_free_memory(cls, device: torch.device | None = None) -> int:
        free, _ = torch.xpu.mem_get_info(device)
        return free

    @classmethod
    def get_device_memory(cls, device: torch.device | None = None) -> tuple[int, int]:
        free, total = torch.xpu.mem_get_info(device)
        return free, total

    @classmethod
    def memory_reserved(cls, device: torch.device | int | None = None) -> int:
        return int(torch.xpu.memory_reserved(device))

    @classmethod
    def get_profiler_cls(cls) -> str:
        """Return XPU-specific profiler that handles XPU events."""
        return "vllm_omni.platforms.xpu.profiler.XPUTorchProfilerWrapper"

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config: VllmConfig) -> IrOpPriorityConfig:
        """Copied from upstream XPUPlatform with inductor-aware logic.

        When inductor is active (compiling) use native as the default;
        otherwise prefer vllm_c where available.
        """
        from vllm.config.compilation import CompilationMode

        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
        default = ["native"] if using_inductor else ["vllm_c", "native"]

        # Mirrors upstream XPUPlatform defaults: `gelu_and_mul_sparse` has no XPU
        # provider, so it must not fall back to `default` (which contains
        # `vllm_c`) via IrOpPriorityConfig.with_default.
        return IrOpPriorityConfig.with_default(default, gelu_and_mul_sparse=["native"])

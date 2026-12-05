# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Persistent compiler caching and opt-in portable mega-cache for Diffusion workers.

By default, PyTorch Inductor stores compiled artifacts under ephemeral
``/tmp/torchinductor_<user>`` directories, which are lost across container or
Colab restarts.  This module aligns Diffusion workers with vLLM's persistent
``VLLM_CACHE_ROOT`` convention by:

1. Computing a deterministic fingerprint over the model, runtime/compile
   configuration, distributed topology, and PyTorch/Inductor toolchain.
2. Redirecting ``TORCHINDUCTOR_CACHE_DIR`` and ``TRITON_CACHE_DIR`` into
   rank-scoped subdirectories under
   ``{VLLM_CACHE_ROOT}/diffusion_compile_cache/{key}/rank{rank}/`` once during
   worker initialization (before model construction and ``torch.compile``),
   while respecting explicit caller overrides of either environment variable.
3. Providing an **opt-in, single-shot** portable Mega-Cache path
   (``VLLM_OMNI_DIFFUSION_MEGA_CACHE=1`` or
   ``VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR``) built on
   ``torch.compiler.save_cache_artifacts`` / ``load_cache_artifacts``.

   Because PyTorch's ``load_cache_artifacts`` populates local caches directly
   without re-registering artifacts in ``CacheArtifactManager``, and repeated
   ``save_cache_artifacts`` calls in the same process can lose earlier entries
   of the same artifact type on deserialization, mega-cache persistence is
   intentionally **one-shot**:
   - If a blob is present at init, it is loaded once and never overwritten by
     the same process.
   - If no blob was loaded, a single atomic export is performed once after
     startup warmup completes.

Note:
    Setting ``VLLM_DISABLE_COMPILE_CACHE=1`` disables Omni's cache-directory
    redirection and opt-in mega-cache operations; it does not forcibly disable
    PyTorch's own default Inductor/Triton caching unless PyTorch's own env vars
    or configs are set.
"""

from __future__ import annotations

import dataclasses
import enum
import errno
import hashlib
import json
import os
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import vllm.envs as vllm_envs
from vllm.logger import init_logger

logger = init_logger(__name__)

DIFFUSION_COMPILE_CACHE_SCHEMA_VERSION = 1

# Track directories assigned by this module (mirrors vLLM's
# initialize_inductor_cache ownership tracking) so caller-supplied overrides
# are preserved while sequential in-process re-initializations update cleanly.
_last_assigned_inductor_dir: str | None = None
_last_assigned_triton_dir: str | None = None
# PyTorch's CacheArtifactManager._serializer is process-global and repeated
# save_cache_artifacts() calls in the same process can drop earlier artifacts
# of the same type on deserialization. Enforce single-shot export process-wide.
_process_mega_cache_exported: bool = False


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def is_diffusion_compile_cache_disabled() -> bool:
    """Return True when Omni's diffusion compile cache management is disabled."""
    return bool(vllm_envs.VLLM_DISABLE_COMPILE_CACHE) or _env_flag("VLLM_OMNI_DISABLE_DIFFUSION_COMPILE_CACHE", False)


def is_diffusion_mega_cache_enabled() -> bool:
    """Return True when opt-in single-shot portable mega-cache is enabled."""
    if is_diffusion_compile_cache_disabled():
        return False
    return _env_flag("VLLM_OMNI_DIFFUSION_MEGA_CACHE", False) or bool(
        os.environ.get("VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR")
    )


def is_diffusion_mega_cache_required() -> bool:
    """Return True when missing/corrupt mega-cache must fail fast."""
    return _env_flag("VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE", False)


def _normalize_fingerprint_value(value: Any, *, _depth: int = 0) -> Any:
    """Deterministically normalize config values for cache-key hashing.

    Avoids unstable object ``repr()`` strings containing memory addresses.
    """
    if _depth > 8:
        return type(value).__qualname__
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, torch.dtype):
        return str(value)
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(k): _normalize_fingerprint_value(v, _depth=_depth + 1)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_fingerprint_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_normalize_fingerprint_value(item, _depth=_depth + 1) for item in value]
        return sorted(normalized, key=lambda x: json.dumps(x, sort_keys=True, default=str))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _normalize_fingerprint_value(getattr(value, field.name), _depth=_depth + 1)
            for field in dataclasses.fields(value)
            if field.init
        }
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return _normalize_fingerprint_value(to_dict(), _depth=_depth + 1)
        except Exception:
            pass
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _normalize_fingerprint_value(model_dump(mode="json"), _depth=_depth + 1)
        except Exception:
            pass
    get_name = getattr(value, "get_name", None)
    if callable(get_name):
        try:
            return {
                "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "name": str(get_name()),
            }
        except Exception:
            pass
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _collect_toolchain_factors(device: torch.device | None = None) -> dict[str, Any]:
    """Collect version, hardware, and compiler configuration factors."""
    factors: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda": getattr(torch.version, "cuda", None) or "",
        "hip": getattr(torch.version, "hip", None) or "",
    }
    try:
        import vllm

        factors["vllm"] = getattr(vllm, "__version__", "")
    except Exception:
        factors["vllm"] = ""
    try:
        import vllm_omni

        factors["vllm_omni"] = getattr(vllm_omni, "__version__", "")
    except Exception:
        factors["vllm_omni"] = ""
    try:
        import triton

        factors["triton"] = getattr(triton, "__version__", "")
    except Exception:
        factors["triton"] = ""

    device_type = device.type if device is not None else "unknown"
    factors["device_type"] = device_type
    device_name = ""
    device_capability = ""
    try:
        from vllm.platforms import current_platform

        if device_type != "cpu":
            device_idx = device.index if device is not None and device.index is not None else 0
            try:
                device_name = str(current_platform.get_device_name(device_idx) or "")
            except TypeError:
                device_name = str(current_platform.get_device_name() or "")
            try:
                cap = current_platform.get_device_capability(device_idx)
            except TypeError:
                cap = current_platform.get_device_capability()
            device_capability = str(cap) if cap is not None else ""
    except Exception:
        pass
    factors["device_name"] = device_name
    factors["device_capability"] = device_capability

    try:
        from torch._inductor.codecache import torch_key

        tk = torch_key()
        factors["torch_key"] = hashlib.sha256(tk).hexdigest()[:16] if isinstance(tk, bytes) else str(tk)
    except Exception:
        factors["torch_key"] = ""

    try:
        from torch._inductor import config as inductor_config

        factors["inductor_config"] = _normalize_fingerprint_value(inductor_config.save_config_portable())
    except Exception:
        factors["inductor_config"] = {}

    try:
        from torch._functorch import config as functorch_config

        factors["functorch_config"] = _normalize_fingerprint_value(functorch_config.save_config_portable())
    except Exception:
        factors["functorch_config"] = {}

    try:
        from torch.compiler import config as compiler_config

        factors["compile_on_one_rank"] = bool(getattr(compiler_config, "compile_on_one_rank", False))
    except Exception:
        factors["compile_on_one_rank"] = False

    return factors


def _collect_parallel_factors(od_config: Any, *, rank: int, world_size: int) -> dict[str, Any]:
    pc = getattr(od_config, "parallel_config", None)
    fields_to_capture = (
        "data_parallel_size",
        "cfg_parallel_size",
        "sequence_parallel_size",
        "ulysses_degree",
        "ring_degree",
        "allgather_degree",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "enable_expert_parallel",
        "use_hsdp",
        "hsdp_shard_size",
        "hsdp_replicate_size",
        "hsdp_data_parallel",
        "ulysses_mode",
        "ulysses_a2a_backend",
        "vae_patch_parallel_size",
        "vae_parallel_mode",
        "text_encoder_tp_size",
    )
    out: dict[str, Any] = {"rank": int(rank), "world_size": int(world_size)}
    if pc is not None:
        for name in fields_to_capture:
            if hasattr(pc, name):
                out[name] = _normalize_fingerprint_value(getattr(pc, name))
    return out


def compute_diffusion_compile_cache_key(
    od_config: Any,
    *,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device | None = None,
) -> str:
    """Compute a deterministic 16-hex-char cache key for a Diffusion worker.

    Covers model identity, compile/graph/kernel/quantization/cache/offload/LoRA
    knobs, distributed topology + rank, and PyTorch/Inductor toolchain state.
    """
    weight_sharing = getattr(od_config, "weight_sharing", None)
    weight_sharing_role = getattr(weight_sharing, "role", None) if weight_sharing is not None else None

    od_factors = {
        "model": getattr(od_config, "model", None),
        "revision": getattr(od_config, "revision", None),
        "model_class_name": getattr(od_config, "model_class_name", None),
        "diffusion_load_format": getattr(od_config, "diffusion_load_format", "default"),
        "custom_pipeline_args": getattr(od_config, "custom_pipeline_args", None),
        "dtype": getattr(od_config, "dtype", None),
        "quantization_config": getattr(od_config, "quantization_config", None),
        "enforce_eager": bool(getattr(od_config, "enforce_eager", False)),
        "diffusion_compile_granularity": getattr(od_config, "diffusion_compile_granularity", "regional"),
        "diffusion_compile_dynamic": bool(getattr(od_config, "diffusion_compile_dynamic", True)),
        "diffusion_use_graph": bool(getattr(od_config, "diffusion_use_graph", False)),
        "enable_cuda_graph_decode": bool(getattr(od_config, "enable_cuda_graph_decode", True)),
        "cuda_graph_persistent_decode": getattr(od_config, "cuda_graph_persistent_decode", None),
        "cache_backend": getattr(od_config, "cache_backend", None),
        "cache_config": getattr(od_config, "cache_config", None),
        "diffusion_attention_backend": getattr(od_config, "diffusion_attention_backend", None),
        "diffusion_attention_config": getattr(od_config, "diffusion_attention_config", None),
        "diffusion_attention_schedule": getattr(od_config, "diffusion_attention_schedule", None),
        "moe_backend": getattr(od_config, "moe_backend", "auto"),
        "linear_backend": getattr(od_config, "linear_backend", "auto"),
        "disable_autocast": bool(getattr(od_config, "disable_autocast", False)),
        "fa_deterministic": getattr(od_config, "fa_deterministic", None),
        "diffusion_kv_mode": getattr(od_config, "diffusion_kv_mode", None),
        "diffusion_kv_cache_dtype": getattr(od_config, "diffusion_kv_cache_dtype", None),
        "diffusion_kv_cache_skip_steps": getattr(od_config, "diffusion_kv_cache_skip_steps", None),
        "diffusion_kv_cache_skip_layers": getattr(od_config, "diffusion_kv_cache_skip_layers", None),
        "stage_id": getattr(od_config, "stage_id", None),
        "stage_role": getattr(od_config, "stage_role", None),
        "model_stage": getattr(od_config, "model_stage", None),
        "lora_path": getattr(od_config, "lora_path", None),
        "lora_backend": getattr(od_config, "lora_backend", None),
        "lora_application": getattr(od_config, "lora_application", None),
        "lora_scale": getattr(od_config, "lora_scale", None),
        "enable_cpu_offload": bool(getattr(od_config, "enable_cpu_offload", False)),
        "enable_layerwise_offload": bool(getattr(od_config, "enable_layerwise_offload", False)),
        "enable_distributed_layerwise_offload": bool(getattr(od_config, "enable_distributed_layerwise_offload", False)),
        "enable_submodule_offload": bool(getattr(od_config, "enable_submodule_offload", False)),
        "diffusion_offload_config": getattr(od_config, "diffusion_offload_config", None),
        "dlo_use_allgather": getattr(od_config, "dlo_use_allgather", None),
        "dlo_chunk_size_mb": getattr(od_config, "dlo_chunk_size_mb", None),
        "dlo_resident_layers": getattr(od_config, "dlo_resident_layers", None),
        "weight_sharing_role": weight_sharing_role,
        "additional_config": getattr(od_config, "additional_config", None),
    }

    payload = {
        "schema": DIFFUSION_COMPILE_CACHE_SCHEMA_VERSION,
        "od_config": _normalize_fingerprint_value(od_factors),
        "parallel": _collect_parallel_factors(od_config, rank=rank, world_size=world_size),
        "toolchain": _collect_toolchain_factors(device=device),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def compute_diffusion_triton_cache_key(*, device: torch.device | None = None) -> str:
    """Compute a rank-independent 16-hex-char Triton cache namespace for this device/toolchain.

    Triton's own content-addressed cache keys already hash source, signature,
    compiler options, backend arch, and ptxas version, so same-host workers on
    identical GPUs can safely share one POSIX-atomic ``TRITON_CACHE_DIR`` while
    isolating autotuning caches across distinct device models or toolchains.
    """
    toolchain = _collect_toolchain_factors(device=device)
    payload = {
        "schema": DIFFUSION_COMPILE_CACHE_SCHEMA_VERSION,
        "torch": toolchain.get("torch", ""),
        "cuda": toolchain.get("cuda", ""),
        "hip": toolchain.get("hip", ""),
        "triton": toolchain.get("triton", ""),
        "device_type": toolchain.get("device_type", ""),
        "device_name": toolchain.get("device_name", ""),
        "device_capability": toolchain.get("device_capability", ""),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _summarize_cache_info(cache_info: Any) -> dict[str, int]:
    """Extract artifact counts from a PyTorch ``CacheInfo`` object."""
    if cache_info is None:
        return {}
    summary: dict[str, int] = {}
    for attr in (
        "inductor_artifacts",
        "autotune_artifacts",
        "aot_autograd_artifacts",
        "pgo_artifacts",
        "precompile_artifacts",
        "precompile_aot_autograd_artifacts",
        "precompile_dynamo_artifacts",
    ):
        items = getattr(cache_info, attr, None)
        if items is not None:
            try:
                summary[attr] = len(items)
            except TypeError:
                pass
    return summary


_HARDLINK_UNSUPPORTED_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "EXDEV", None),
        getattr(errno, "EPERM", None),
        getattr(errno, "ENOTSUP", None),
        getattr(errno, "EOPNOTSUPP", None),
        getattr(errno, "ENOSYS", None),
    )
    if code is not None
)


def _atomic_write_bytes_exclusive(path: str, payload: bytes) -> bool:
    """Atomically publish *payload* to *path* without clobbering an existing file.

    Uses ``os.link`` from a unique temporary sibling so two concurrent exporters
    never overwrite each other (the loser observes ``FileExistsError`` and
    returns ``False``). When the filesystem does not support hard links, falls
    back to an exclusive sibling lockfile (``O_CREAT | O_EXCL``) around an
    existence check + ``os.replace`` so concurrent exporters still never
    clobber a winner.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    lock_path = f"{path}.pub.lock"
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp_path, path)
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            if exc.errno not in _HARDLINK_UNSUPPORTED_ERRNOS:
                raise
            try:
                lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                return False
            try:
                os.close(lock_fd)
                if os.path.exists(path):
                    return False
                os.replace(tmp_path, path)
                return True
            finally:
                try:
                    os.unlink(lock_path)
                except OSError:
                    pass
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


def _best_effort_trigger_inductor_lazy_init(device: torch.device | None) -> None:
    """Trigger Inductor lazy initializers once on accelerator devices."""
    if device is None or device.type == "cpu":
        return
    try:
        from vllm.compilation.compiler_interface import trigger_inductor_lazy_init

        trigger_inductor_lazy_init(device)
    except Exception:
        pass


class DiffusionCompileCacheManager:
    """Manages persistent local Inductor/Triton caches and opt-in mega-cache
    export/import for a single Diffusion worker rank.
    """

    def __init__(
        self,
        od_config: Any,
        *,
        rank: int = 0,
        world_size: int = 1,
        device: torch.device | None = None,
    ) -> None:
        self.od_config = od_config
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.device = device

        self.enabled: bool = not is_diffusion_compile_cache_disabled() and not bool(
            getattr(od_config, "enforce_eager", False)
        )
        self.cache_key: str | None = None
        self.triton_cache_key: str | None = None
        self.base_cache_dir: str | None = None
        self.inductor_cache_dir: str | None = None
        self.triton_cache_dir: str | None = None
        self.inductor_dir_overridden: bool = False
        self.triton_dir_overridden: bool = False

        self.mega_cache_enabled: bool = self.enabled and is_diffusion_mega_cache_enabled()
        self.mega_cache_required: bool = self.mega_cache_enabled and is_diffusion_mega_cache_required()
        self.mega_cache_path: str | None = None
        self.mega_cache_blob_loaded: bool = False
        self.mega_cache_load_time_s: float = 0.0
        self.mega_cache_loaded_artifacts: dict[str, int] = {}

        self._mega_cache_save_attempted: bool = False
        self.mega_cache_saved: bool = False
        self.mega_cache_save_time_s: float = 0.0
        self.mega_cache_saved_bytes: int = 0
        self.mega_cache_saved_artifacts: dict[str, int] = {}

        self._initialized: bool = False

    def initialize(self) -> None:
        """Configure local Inductor/Triton cache dirs and optionally import mega-cache.

        Must be called once before pipeline construction and ``torch.compile``.
        """
        global _last_assigned_inductor_dir, _last_assigned_triton_dir

        if self._initialized or not self.enabled:
            self._initialized = True
            return

        # Ensure PyTorch's local cache flags are active before hashing compiler config.
        try:
            torch._inductor.config.fx_graph_cache = True
            torch._inductor.config.autotune_local_cache = True
        except Exception:
            pass

        self.cache_key = compute_diffusion_compile_cache_key(
            self.od_config,
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
        )
        self.triton_cache_key = compute_diffusion_triton_cache_key(device=self.device)
        cache_root = os.path.expanduser(os.environ.get("VLLM_CACHE_ROOT") or vllm_envs.VLLM_CACHE_ROOT)
        self.base_cache_dir = os.path.join(
            cache_root,
            "diffusion_compile_cache",
            self.cache_key,
            f"rank{self.rank}",
        )

        # Respect explicit caller TORCHINDUCTOR_CACHE_DIR; only assign when unset
        # or owned by an earlier DiffusionCompileCacheManager in this process.
        existing_inductor = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
        if existing_inductor and existing_inductor != _last_assigned_inductor_dir:
            self.inductor_cache_dir = existing_inductor
            self.inductor_dir_overridden = True
        else:
            inductor_dir = os.path.join(self.base_cache_dir, "inductor_cache")
            os.makedirs(inductor_dir, exist_ok=True)
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
            _last_assigned_inductor_dir = inductor_dir
            self.inductor_cache_dir = inductor_dir
            self.inductor_dir_overridden = False

        existing_triton = os.environ.get("TRITON_CACHE_DIR")
        if existing_triton and existing_triton != _last_assigned_triton_dir:
            self.triton_cache_dir = existing_triton
            self.triton_dir_overridden = True
        else:
            triton_dir = os.path.join(
                cache_root,
                "diffusion_compile_cache",
                "triton",
                self.triton_cache_key,
            )
            os.makedirs(triton_dir, exist_ok=True)
            os.environ["TRITON_CACHE_DIR"] = triton_dir
            _last_assigned_triton_dir = triton_dir
            self.triton_cache_dir = triton_dir
            self.triton_dir_overridden = False

        logger.info(
            "Worker %d: Diffusion compile cache initialized (key=%s, inductor_dir=%s, triton_dir=%s).",
            self.rank,
            self.cache_key,
            self.inductor_cache_dir,
            self.triton_cache_dir,
        )

        if self.mega_cache_enabled:
            mega_root = os.environ.get("VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR")
            if mega_root:
                mega_dir = os.path.join(os.path.expanduser(mega_root), self.cache_key)
            else:
                mega_dir = os.path.join(cache_root, "diffusion_compile_cache", self.cache_key)
            self.mega_cache_path = os.path.join(mega_dir, f"mega_cache_rank{self.rank}.bin")
            self._maybe_load_mega_cache()

        _best_effort_trigger_inductor_lazy_init(self.device)
        self._initialized = True

    def _maybe_load_mega_cache(self) -> None:
        if not self.mega_cache_enabled or not self.mega_cache_path:
            return
        load_fn = getattr(torch.compiler, "load_cache_artifacts", None)
        if not callable(load_fn):
            msg = "torch.compiler.load_cache_artifacts is not available in this PyTorch version."
            if self.mega_cache_required:
                raise RuntimeError(msg)
            logger.warning("Worker %d: %s Skipping mega-cache load.", self.rank, msg)
            return

        if not os.path.isfile(self.mega_cache_path):
            if self.mega_cache_required:
                raise FileNotFoundError(
                    f"Required diffusion mega-cache blob not found at {self.mega_cache_path} "
                    "(VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE=1)."
                )
            logger.info(
                "Worker %d: No existing diffusion mega-cache blob at %s (cold start).",
                self.rank,
                self.mega_cache_path,
            )
            return

        t0 = time.perf_counter()
        try:
            with open(self.mega_cache_path, "rb") as f:
                blob = f.read()
            cache_info = load_fn(blob)
            if cache_info is None:
                raise RuntimeError("torch.compiler.load_cache_artifacts returned None (blob rejected or corrupted)")
            self.mega_cache_load_time_s = time.perf_counter() - t0
            self.mega_cache_blob_loaded = True
            self.mega_cache_loaded_artifacts = _summarize_cache_info(cache_info)
            logger.info(
                "Worker %d: Loaded diffusion mega-cache blob %s (%d bytes) in %.3fs (artifacts=%s).",
                self.rank,
                self.mega_cache_path,
                len(blob),
                self.mega_cache_load_time_s,
                self.mega_cache_loaded_artifacts,
            )
        except Exception as exc:
            self.mega_cache_load_time_s = time.perf_counter() - t0
            if self.mega_cache_required:
                raise RuntimeError(
                    f"Failed to load required diffusion mega-cache blob {self.mega_cache_path}: {exc}"
                ) from exc
            logger.warning(
                "Worker %d: Failed to load diffusion mega-cache blob %s (%s); continuing with local cache/compile.",
                self.rank,
                self.mega_cache_path,
                exc,
            )

    def maybe_save_mega_cache(self) -> bool:
        """Export compiled artifacts once per process after startup warmup (single-shot).

        Never overwrites a blob that was already loaded in this process and
        never invokes ``save_cache_artifacts()`` more than once per process,
        avoiding PyTorch's incremental-serialization artifact-loss bugs.
        """
        global _process_mega_cache_exported

        if not self.mega_cache_enabled or not self.mega_cache_path:
            return False
        if self._mega_cache_save_attempted or self.mega_cache_blob_loaded:
            return False
        if _process_mega_cache_exported:
            logger.info(
                "Worker %d: Skipping diffusion mega-cache export for %s because this process "
                "already exported compile cache artifacts (PyTorch CacheArtifactManager is process-global).",
                self.rank,
                self.mega_cache_path,
            )
            self._mega_cache_save_attempted = True
            return False
        self._mega_cache_save_attempted = True

        save_fn = getattr(torch.compiler, "save_cache_artifacts", None)
        if not callable(save_fn):
            logger.debug("Worker %d: torch.compiler.save_cache_artifacts unavailable; skipping export.", self.rank)
            return False

        # Never clobber an existing blob created by another process.
        if os.path.isfile(self.mega_cache_path):
            logger.info(
                "Worker %d: Diffusion mega-cache blob %s already exists; skipping overwrite.",
                self.rank,
                self.mega_cache_path,
            )
            return False

        t0 = time.perf_counter()
        try:
            result = save_fn()
            if result is None:
                logger.debug("Worker %d: No new compile cache artifacts to export.", self.rank)
                return False
            artifact_bytes, cache_info = result
            if not artifact_bytes:
                return False
            # Mark serialization consumed immediately before disk publication so
            # a write failure (e.g. ENOSPC) cannot trigger a second save_fn()
            # call in this process and lose earlier artifact entries.
            _process_mega_cache_exported = True
            published = _atomic_write_bytes_exclusive(self.mega_cache_path, artifact_bytes)
            self.mega_cache_save_time_s = time.perf_counter() - t0
            if not published:
                logger.info(
                    "Worker %d: Diffusion mega-cache blob %s was published concurrently; keeping existing file.",
                    self.rank,
                    self.mega_cache_path,
                )
                return False
            self.mega_cache_saved = True
            self.mega_cache_saved_bytes = len(artifact_bytes)
            self.mega_cache_saved_artifacts = _summarize_cache_info(cache_info)
            logger.info(
                "Worker %d: Saved diffusion mega-cache blob %s (%d bytes) in %.3fs (artifacts=%s).",
                self.rank,
                self.mega_cache_path,
                self.mega_cache_saved_bytes,
                self.mega_cache_save_time_s,
                self.mega_cache_saved_artifacts,
            )
            return True
        except Exception as exc:
            self.mega_cache_save_time_s = time.perf_counter() - t0
            logger.warning(
                "Worker %d: Failed to save diffusion mega-cache blob %s: %s",
                self.rank,
                self.mega_cache_path,
                exc,
            )
            return False

    def get_stats(self) -> dict[str, Any]:
        """Return JSON-serializable compile cache status and timing telemetry."""
        return {
            "rank": self.rank,
            "enabled": self.enabled,
            "cache_key": self.cache_key,
            "triton_cache_key": self.triton_cache_key,
            "inductor_cache_dir": self.inductor_cache_dir,
            "triton_cache_dir": self.triton_cache_dir,
            "inductor_dir_overridden": self.inductor_dir_overridden,
            "triton_dir_overridden": self.triton_dir_overridden,
            "mega_cache_enabled": self.mega_cache_enabled,
            "mega_cache_required": self.mega_cache_required,
            "mega_cache_path": self.mega_cache_path,
            "mega_cache_blob_loaded": self.mega_cache_blob_loaded,
            "mega_cache_load_time_s": self.mega_cache_load_time_s,
            "mega_cache_loaded_artifacts": dict(self.mega_cache_loaded_artifacts),
            "mega_cache_saved": self.mega_cache_saved,
            "mega_cache_save_time_s": self.mega_cache_save_time_s,
            "mega_cache_saved_bytes": self.mega_cache_saved_bytes,
            "mega_cache_saved_artifacts": dict(self.mega_cache_saved_artifacts),
        }

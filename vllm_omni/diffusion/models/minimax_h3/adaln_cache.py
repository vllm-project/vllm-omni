# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Default exact AdaLN memoization and optional weight-bound startup sidecars.

This is not a cross-step approximation. The main blocks' and final layer's
AdaLN outputs are reused only for identical inputs and unchanged weights. All
weights remain available for new schedules and adapters. Legacy experimental
sidecars without weight identities are rejected.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors import safe_open
from torch import nn

from vllm_omni.diffusion.cache.exact_projection_cache import (
    ExactProjectionCache,
    tensor_digest,
)
from vllm_omni.diffusion.cache.exact_projection_cache import (
    canonical_json as canonical_json,
)
from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.distributed.utils import sync_stage_errors

from .time_request import minimax_h3_time_shift_sigmas

if TYPE_CHECKING:
    from .minimax_h3_transformer import MiniMaxH3DiTArchConfig

FORMAT_VERSION = "4"
MODES = {
    "t2va": ("video", "audio"),
    "fl2va": ("video", "audio", "image"),
    "ref2va-image": ("video", "audio", "image"),
    "ref2va-audio": ("video", "audio", "audio_ref"),
    "ref2va-mixed": ("video", "audio", "image", "audio_ref"),
}
PAYLOAD_NAMES = frozenset({"plan_timesteps", "plan_lengths", "time_embeddings", "block_params", "final_params"})


class MiniMaxH3RuntimeAdalnCache(ExactProjectionCache):
    """Exact projection caching with optional H3 schedule-bound sidecar or
    online checkpoint-streamed AdaLN results (releasing the 24.2 GiB weights)."""

    def __init__(
        self,
        *,
        max_bytes: int = 256 * 1024**2,
        offload_weights: bool = False,
        online_checkpoint: bool = False,
    ) -> None:
        super().__init__(max_bytes=max_bytes)
        self.offload_weights = offload_weights
        self.online_checkpoint = online_checkpoint
        self.sidecar: MiniMaxH3AdalnCache | None = None
        self._sidecar_signatures: dict[str, Any] = {}
        self._sidecar_plan: int | None = None
        self._online_tensor_files: dict[str, str] = {}
        self._online_num_layers: int = 0
        self._online_plans: OrderedDict[tuple[Hashable, tuple[object, ...]], dict[str, torch.Tensor]] = OrderedDict()
        self._online_plan_bytes: dict[tuple[Hashable, tuple[object, ...]], int] = {}
        self._online_bytes: int = 0
        self._online_row_elems: int = 0
        self._online_row_bytes: int = 0
        self._online_observed_row_bytes: dict[tuple[object, ...], int] = {}
        self._online_active_keys: frozenset[tuple[Hashable, tuple[object, ...]]] = frozenset()
        self._online_lookup_miss: bool = False
        self._online_transient: tuple[tuple[Hashable, tuple[object, ...]], dict[str, torch.Tensor]] | None = None

    def _clear_online_plans(self) -> None:
        self._online_plans.clear()
        self._online_plan_bytes.clear()
        self._online_bytes = 0
        self._online_observed_row_bytes.clear()
        self._online_active_keys = frozenset()
        self._online_transient = None

    def clear(self) -> None:
        super().clear()
        self.sidecar = None
        self._sidecar_signatures.clear()
        self._sidecar_plan = None
        self._clear_online_plans()

    def release_online_transient(self) -> None:
        """Drop any single-step overflow plan and unpin the finished request's schedule."""
        self._online_transient = None
        self._online_active_keys = frozenset()

    def bind_online_checkpoint(
        self,
        weights_dir: str | Path,
        *,
        num_layers: int,
        weight_files: Sequence[str | Path] | None = None,
    ) -> None:
        """Bind native safetensors shards for on-demand AdaLN projection, preferring index weight_map."""
        from vllm_omni.diffusion.model_loader.diffusers_loader import SAFETENSORS_INDEX_FILES

        root = Path(weights_dir)
        required = projection_names(num_layers)
        index_paths = [root / name for name in SAFETENSORS_INDEX_FILES if (root / name).is_file()]
        if len(index_paths) > 1:
            raise ValueError(f"Multiple safetensors index files under {root}: {[p.name for p in index_paths]}")

        tensor_files: dict[str, str] = {}
        if index_paths:
            index_data = json.loads(index_paths[0].read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Weight index {index_paths[0]} must contain a non-empty `weight_map`")
            allowed = {Path(p).resolve() for p in weight_files} if weight_files is not None else None
            for name in sorted(required):
                rel = weight_map.get(name)
                if not isinstance(rel, str) or not rel:
                    raise ValueError(f"Weight index {index_paths[0]} missing valid shard for {name!r}")
                shard = root / rel
                if not shard.is_file():
                    raise FileNotFoundError(f"Indexed AdaLN shard missing: {shard}")
                if allowed is not None and shard.resolve() not in allowed:
                    raise ValueError(f"Indexed AdaLN shard {shard} was not prepared by the loader")
                tensor_files[name] = str(shard)
        else:
            files = sorted(str(p) for p in (weight_files if weight_files is not None else root.glob("*.safetensors")))
            for file_path in files:
                with safe_open(file_path, framework="pt", device="cpu") as handle:
                    for key in required.intersection(handle.keys()):
                        if key in tensor_files:
                            raise ValueError(
                                f"Duplicate MiniMax H3 AdaLN weight {key!r} across {tensor_files[key]!r}, {file_path!r}"
                            )
                        tensor_files[key] = file_path
            if missing_keys := sorted(required - tensor_files.keys()):
                raise ValueError(f"MiniMax H3 online AdaLN missing native weights under {root}: {missing_keys[:4]}")

        biases_by_file: dict[str, list[str]] = {}
        for prefix in (
            *(f"blocks.{i}.adaln_proj.linear" for i in range(num_layers)),
            "final_layer.adaln_proj.linear",
        ):
            bias_name = f"{prefix}.bias"
            biases_by_file.setdefault(tensor_files[bias_name], []).append(bias_name)
        row_elems = 0
        for file_path, bias_names in biases_by_file.items():
            with safe_open(file_path, framework="pt", device="cpu") as handle:
                for bias_name in bias_names:
                    row_elems += int(handle.get_slice(bias_name).get_shape()[0])

        self._online_tensor_files = tensor_files
        self._online_num_layers = num_layers
        self._online_row_elems = row_elems
        self._online_row_bytes = row_elems * torch.bfloat16.itemsize
        self._clear_online_plans()

    def _expected_online_row_bytes(self, device_type: str, num_key: tuple[object, ...]) -> int:
        observed = self._online_observed_row_bytes.get(num_key)
        if observed is not None:
            return observed
        if self._online_row_elems > 0:
            out_dtype = (
                torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else torch.bfloat16
            )
            return self._online_row_elems * out_dtype.itemsize
        return self._online_row_bytes

    def _get_online_plan(
        self,
        cache_key: tuple[Hashable, tuple[object, ...]],
        *,
        touch: bool = True,
    ) -> dict[str, torch.Tensor] | None:
        plan = self._online_plans.get(cache_key)
        if plan is not None:
            if touch:
                self._online_plans.move_to_end(cache_key)
            return plan
        if self._online_transient is not None and self._online_transient[0] == cache_key:
            return self._online_transient[1]
        return None

    def _evict_online_lru(
        self,
        needed_bytes: int,
        protected: frozenset[tuple[Hashable, tuple[object, ...]]],
    ) -> bool:
        if self._online_bytes + needed_bytes <= self.max_bytes:
            return True
        if needed_bytes > self.max_bytes:
            return False
        evictable = sum(size for key, size in self._online_plan_bytes.items() if key not in protected)
        if self._online_bytes - evictable + needed_bytes > self.max_bytes:
            return False
        for key in list(self._online_plans):
            if key in protected:
                continue
            self._online_plans.pop(key)
            self._online_bytes -= self._online_plan_bytes.pop(key)
            if self._online_bytes + needed_bytes <= self.max_bytes:
                return True
        return False

    def prefill_online_plans(self, embeddings: Mapping[str, torch.Tensor]) -> None:
        """Stream AdaLN weights layer by layer from safetensors within the cache budget.

        Non-CUDA accelerators open safetensors views on CPU before staging each
        rank's BF16 shard onto the target device, avoiding indexless rank-0
        misrouting and unsupported backend device strings. Plans that fit within
        ``max_bytes`` stay in ``_online_plans`` with LRU eviction across
        schedules (pinning the active schedule to avoid cyclic self-eviction);
        any overflow builds only the active step into ``_online_transient``
        until step change or request exit.
        """
        if not embeddings or not self.online_checkpoint:
            return
        if not self._online_tensor_files:
            raise RuntimeError("MiniMax H3 online AdaLN checkpoint files were not bound before forward")

        first_digest, first_emb = next(iter(embeddings.items()))
        device = first_emb.device
        num_key = self._numerical_settings(device.type)
        schedule_keys = frozenset((d, num_key) for d in embeddings)
        if not self._online_lookup_miss or not (schedule_keys <= self._online_active_keys):
            self._online_active_keys = schedule_keys
        protected = self._online_active_keys

        missing = [(d, e) for d, e in embeddings.items() if self._get_online_plan((d, num_key)) is None]
        if not missing:
            return

        row_bytes = self._expected_online_row_bytes(device.type, num_key)
        if row_bytes > 0:
            evictable_bytes = sum(size for k, size in self._online_plan_bytes.items() if k not in protected)
            remaining_bytes = max(0, self.max_bytes - (self._online_bytes - evictable_bytes))
            fitting: list[tuple[str, torch.Tensor]] = []
            reserved_bytes = 0
            for digest, emb in missing:
                if emb.requires_grad:
                    continue
                req_bytes = int(emb.shape[0]) * row_bytes
                if req_bytes <= self.max_bytes and req_bytes <= remaining_bytes:
                    fitting.append((digest, emb))
                    remaining_bytes -= req_bytes
                    reserved_bytes += req_bytes
            first_ready = self._get_online_plan((first_digest, num_key), touch=False) is not None or any(
                d == first_digest for d, _ in fitting
            )
            if fitting:
                if self._online_transient is not None and self._online_transient[0] != (first_digest, num_key):
                    self._online_transient = None
                self._evict_online_lru(reserved_bytes, protected)
                missing = fitting
            elif not first_ready:
                self._online_transient = None
                missing = [(first_digest, first_emb)]
            else:
                return

        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
            tensor_model_parallel_all_gather,
        )
        from vllm.distributed.parallel_state import get_tp_group, model_parallel_is_initialized

        tp_size = get_tensor_model_parallel_world_size() if model_parallel_is_initialized() else 1
        tp_rank = get_tensor_model_parallel_rank() if model_parallel_is_initialized() else 0
        tp_cpu_group = get_tp_group().cpu_group if tp_size > 1 else None
        error_status = torch.zeros(1, dtype=torch.int32, device="cpu") if tp_cpu_group is not None else None
        guard = (
            (lambda: sync_stage_errors("MiniMax H3 online AdaLN", tp_cpu_group, error_status))
            if tp_cpu_group is not None
            else nullcontext
        )
        open_device = (
            f"cuda:{device.index if device.index is not None else torch.accelerator.current_device_index()}"
            if device.type == "cuda"
            else "cpu"
        )
        check_request_cancellation()
        with guard():
            silu_inputs = [(d, torch.nn.functional.silu(e).to(dtype=torch.bfloat16)) for d, e in missing]
        built: dict[str, dict[str, torch.Tensor]] = {d: {} for d, _ in silu_inputs}
        prefixes = [
            *(f"blocks.{i}.adaln_proj.linear" for i in range(self._online_num_layers)),
            "final_layer.adaln_proj.linear",
        ]

        with ExitStack() as stack:
            handles: dict[str, Any] = {}

            def read_shard(tensor_name: str) -> torch.Tensor:
                file_path = self._online_tensor_files[tensor_name]
                handle = handles.get(file_path)
                if handle is None:
                    handle = handles[file_path] = stack.enter_context(
                        safe_open(file_path, framework="pt", device=open_device)
                    )
                if tp_size == 1:
                    tensor = handle.get_tensor(tensor_name)
                else:
                    tensor_slice = handle.get_slice(tensor_name)
                    out_features = tensor_slice.get_shape()[0]
                    if out_features % tp_size != 0:
                        raise ValueError(f"AdaLN {tensor_name!r} width {out_features} not divisible by tp={tp_size}")
                    shard = out_features // tp_size
                    tensor = tensor_slice[tp_rank * shard : (tp_rank + 1) * shard]
                return tensor.to(device=device, dtype=torch.bfloat16)

            for prefix in prefixes:
                check_request_cancellation()
                local_outputs: list[tuple[str, torch.Tensor]] = []
                with guard():
                    weight, bias = read_shard(f"{prefix}.weight"), read_shard(f"{prefix}.bias")
                    for digest, x in silu_inputs:
                        local_outputs.append((digest, torch.nn.functional.linear(x, weight, bias)))
                    del weight, bias
                for digest, out in local_outputs:
                    built[digest][prefix] = tensor_model_parallel_all_gather(out) if tp_size > 1 else out

        for digest, plan_tensors in built.items():
            plan_bytes = sum(t.numel() * t.element_size() for t in plan_tensors.values())
            rows = int(embeddings[digest].shape[0])
            if rows > 0:
                actual_row_bytes = plan_bytes // rows
                self._online_observed_row_bytes[num_key] = actual_row_bytes
                if self._online_row_bytes == 0:
                    self._online_row_bytes = actual_row_bytes
            cache_key = (digest, num_key)
            if not embeddings[digest].requires_grad and self._evict_online_lru(plan_bytes, protected):
                self._online_plans[cache_key] = plan_tensors
                self._online_plans.move_to_end(cache_key)
                self._online_plan_bytes[cache_key] = plan_bytes
                self._online_bytes += plan_bytes
            elif len(built) == 1 or digest == first_digest:
                self._online_transient = (cache_key, plan_tensors)

    def lookup_online(self, name: str, t_emb: torch.Tensor) -> torch.Tensor:
        """Return one cached or single-step transient online AdaLN projection tensor."""
        digest = self._key if self._key is not None else tensor_digest(t_emb)
        cache_key = (digest, self._numerical_settings(t_emb.device.type))
        plan = self._get_online_plan(cache_key)
        if plan is None:
            self._online_lookup_miss = True
            try:
                self.prefill_online_plans({digest: t_emb})
            finally:
                self._online_lookup_miss = False
            plan = self._get_online_plan(cache_key)
            if plan is None:
                raise RuntimeError(f"MiniMax H3 online AdaLN plan missing after prefill for digest {digest!r}")
        return plan[name]

    def seed(self, sidecar: MiniMaxH3AdalnCache, modules: Mapping[str, nn.Module]) -> None:
        # A rejected seed must not retain the sidecar's device payload.
        signatures = {name: self._signature(module) for name, module in modules.items()}
        self.sidecar = sidecar
        self._sidecar_signatures = signatures

    @torch.compiler.disable
    def prepare(
        self,
        embedding: torch.Tensor,
        *,
        key: Any | None = None,
        digest: str | None = None,
    ) -> None:
        # Hashing and cache bookkeeping stay outside compiled tensor compute.
        # Regional compilation already calls this from the model's outer loop;
        # this boundary also preserves reuse under full-model compilation.
        self._sidecar_plan = None
        super().prepare(embedding, key=key, digest=digest)
        if self._online_transient is not None and self._online_transient[0][0] != self._key:
            self._online_transient = None
        if self._key is None or self.sidecar is None:
            return
        if math_identity(embedding.device) != self.sidecar.manifest["math"]:
            self.sidecar = None
            return
        self._sidecar_plan = self.sidecar._embedding_plans.get(self._key)

    def prefill_projection(
        self,
        name: str,
        module: nn.Module,
        embeddings: Mapping[str, torch.Tensor],
        compute: Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor]],
        *,
        output_bytes_per_row: int,
    ) -> None:
        """Fill the exact TP1 cache while the projection is materialized once."""
        from vllm.distributed import get_tensor_model_parallel_world_size

        if (
            not self.max_bytes
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or get_tensor_model_parallel_world_size() != 1
            or self._has_forward_hooks(module)
        ):
            return
        try:
            signature = self._signature(module)
        except RuntimeError:
            return

        remaining_bytes = self.max_bytes - self._bytes
        missing = {}
        for digest, embedding in embeddings.items():
            key = digest, name, self._numerical_settings(embedding.device.type)
            entry = self._entries.get(key)
            if entry is not None and entry[0] == signature:
                continue
            required_bytes = embedding.shape[0] * output_bytes_per_row
            if entry is not None:
                required_bytes -= entry[2]
            if required_bytes <= remaining_bytes:
                missing[key] = embedding
                remaining_bytes -= required_bytes
        if not missing:
            return

        values = compute(tuple(missing.values()))
        if self._signature(module) == signature:
            for key, value in zip(missing, values, strict=True):
                self._store(key, signature, value)

    def _lookup_precomputed(self, name: str, embedding: torch.Tensor, signature: Any) -> torch.Tensor | None:
        if (
            self.sidecar is None
            or self._sidecar_plan is None
            or self._sidecar_signatures.get(name) != signature
            or torch.is_autocast_enabled(embedding.device.type)
            or math_identity(embedding.device) != self.sidecar.manifest["math"]
        ):
            return None
        index, count = self._sidecar_plan, embedding.shape[0]
        if name.startswith("blocks."):
            return self.sidecar.block_params[index, :count, int(name.split(".")[1])].contiguous()
        return self.sidecar.final_params[index, :count].contiguous()


def file_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def projection_names(num_layers: int) -> frozenset[str]:
    prefixes = [f"blocks.{i}.adaln_proj.linear" for i in range(num_layers)]
    prefixes.append("final_layer.adaln_proj.linear")
    return frozenset(f"{prefix}.{kind}" for prefix in prefixes for kind in ("weight", "bias"))


def input_names(num_layers: int) -> frozenset[str]:
    return projection_names(num_layers) | {
        f"time_embedder.{module}.{kind}" for module in ("proj_in", "proj_out") for kind in ("weight", "bias")
    }


def architecture(arch: MiniMaxH3DiTArchConfig) -> dict[str, int]:
    return {
        key: getattr(arch, key)
        for key in ("num_layers", "hidden_size", "timestep_input_dim", "time_embed_hidden_size", "time_embed_dim")
    }


def math_identity(device: torch.device) -> dict[str, Any]:
    """Conservatively bind the builder's numerical environment (TP1 only)."""
    result = {
        "torch": str(torch.__version__),
        "device_type": device.type,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if device.type == "cuda":
        from vllm_omni.platforms import current_omni_platform

        capability = current_omni_platform.get_device_capability(device.index or 0)
        result.update(
            cuda=torch.version.cuda,
            capability=list(capability) if capability is not None else None,
            allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            allow_bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
    return result


def schedule_contract(
    *, mode: str, num_steps: int, base_schedule: Sequence[float] | None, flow_shift: float, audio_flow_shift: float
) -> dict[str, Any]:
    if mode not in MODES:
        raise ValueError(f"Unsupported AdaLN cache mode: {mode}")
    if type(num_steps) is not int or num_steps < (2 if base_schedule is None else 1):
        raise ValueError("AdaLN cache requires a positive complete denoising schedule")
    for value in (flow_shift, audio_flow_shift):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("AdaLN cache shifts must be finite and positive")
    if base_schedule is not None:
        from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule

        schedule = DMD2SigmaSchedule.from_positions(base_schedule)
        if schedule.num_inference_steps != num_steps:
            raise ValueError("AdaLN cache step count does not match the explicit schedule")
        base_schedule = schedule.base_schedule
    return dict(
        mode=mode,
        num_steps=num_steps,
        base_schedule=list(base_schedule) if base_schedule is not None else None,
        flow_shift=float(flow_shift),
        audio_flow_shift=float(audio_flow_shift),
    )


def timestep_plans(contract: Mapping[str, Any]) -> list[torch.Tensor]:
    """Use the serving scheduler and its conditioning timesteps, without interpolation."""
    from .denoise_loop import MINIMAX_H3_AUDIO_REF_COND_TIMESTEP, MINIMAX_H3_IMGVID_COND_TIMESTEP

    video = minimax_h3_time_shift_sigmas(
        num_steps=contract["num_steps"], shift_scale=contract["flow_shift"], base_schedule=contract["base_schedule"]
    )
    audio = minimax_h3_time_shift_sigmas(
        num_steps=contract["num_steps"],
        shift_scale=contract["audio_flow_shift"],
        base_schedule=contract["base_schedule"],
    )
    plans: dict[tuple[float, ...], torch.Tensor] = {}
    for video_sigma, audio_sigma in zip(video[:-1], audio[:-1], strict=True):
        values = {
            "video": 1.0 - video_sigma,
            "audio": 1.0 - audio_sigma,
            "image": max(1.0 - video_sigma, MINIMAX_H3_IMGVID_COND_TIMESTEP),
            "audio_ref": max(1.0 - audio_sigma, MINIMAX_H3_AUDIO_REF_COND_TIMESTEP),
        }
        plan = torch.tensor([values[key] for key in MODES[contract["mode"]]], dtype=torch.float32).unique(sorted=True)
        plans[tuple(plan.tolist())] = plan
    return list(plans.values())


class MiniMaxH3AdalnCache(nn.Module):
    """Validate an optional sidecar, then verify its weights at load.

    Hashes are checked against the *post-fusion* stream, before TP conversion.
    They cover all inputs of the cached computation, not unrelated QKV/MLP
    weights. A fixed adapter has an additional complete-file identity.
    """

    block_params: torch.Tensor
    final_params: torch.Tensor
    plan_timesteps: torch.Tensor
    plan_lengths: torch.Tensor
    time_embeddings: torch.Tensor

    def __init__(self, arch: MiniMaxH3DiTArchConfig, *, path: str, model_variant: str) -> None:
        super().__init__()
        self.path = str(Path(path).expanduser().resolve())
        self.arch = arch
        self._verified: set[str] = set()
        self._adapter_bound = False
        self._ready = False
        with safe_open(self.path, framework="pt", device="cpu") as source:
            metadata = source.metadata() or {}
            if metadata.get("format_version") != FORMAT_VERSION:
                raise ValueError("Rebuild the AdaLN cache: a weight-bound format-v4 sidecar is required")
            try:
                manifest = json.loads(metadata["manifest"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Invalid AdaLN cache manifest") from exc
            required = {"architecture", "model_variant", "schedule", "adapter_sha256", "weights", "payload", "math"}
            if not isinstance(manifest, dict) or set(manifest) != required:
                raise ValueError("Invalid AdaLN cache manifest fields")
            if any(
                not isinstance(manifest[key], dict)
                for key in ("architecture", "schedule", "weights", "payload", "math")
            ):
                raise ValueError("Invalid AdaLN cache manifest objects")
            if manifest["architecture"] != architecture(arch) or manifest["model_variant"] != model_variant:
                raise ValueError("AdaLN cache model variant or architecture mismatch")
            contract = schedule_contract(**manifest["schedule"])
            variant = "ref2va" if contract["mode"].startswith("ref2va") else "fl2va"
            if variant != model_variant:
                raise ValueError("AdaLN cache task does not match model variant")
            if set(manifest["weights"]) != input_names(arch.num_layers):
                raise ValueError("AdaLN cache must cover exactly the time embedding and AdaLN parameters")
            if set(source.keys()) != PAYLOAD_NAMES or set(manifest["payload"]) != PAYLOAD_NAMES:
                raise ValueError("Invalid AdaLN cache payload keys")
            for digest in [*manifest["weights"].values(), *manifest["payload"].values()]:
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError("Invalid AdaLN cache SHA256 digest")
            adapter = manifest["adapter_sha256"]
            if adapter is not None and (
                not isinstance(adapter, str) or len(adapter) != 64 or any(c not in "0123456789abcdef" for c in adapter)
            ):
                raise ValueError("Invalid AdaLN cache adapter identity")
            payload = {name: source.get_tensor(name) for name in PAYLOAD_NAMES}
        plans = timestep_plans(contract)
        width = max(len(plan) for plan in plans)
        expected_lengths = torch.tensor([len(plan) for plan in plans], dtype=torch.int64)
        expected_plans = torch.zeros((len(plans), width), dtype=torch.float32)
        for index, plan in enumerate(plans):
            expected_plans[index, : len(plan)] = plan
        shapes = {
            "block_params": ((len(plans), width, arch.num_layers, 18 * arch.hidden_size), torch.bfloat16),
            "final_params": ((len(plans), width, 2 * arch.hidden_size), torch.bfloat16),
            "time_embeddings": ((len(plans), width, arch.time_embed_dim), torch.float32),
            "plan_timesteps": (tuple(expected_plans.shape), torch.float32),
            "plan_lengths": (tuple(expected_lengths.shape), torch.int64),
        }
        for name, value in payload.items():
            shape, dtype = shapes[name]
            if tuple(value.shape) != shape or value.dtype != dtype or not bool(torch.isfinite(value).all()):
                raise ValueError(f"Invalid AdaLN cache tensor: {name}")
            if tensor_digest(value) != manifest["payload"][name]:
                raise ValueError(f"AdaLN cache payload checksum mismatch: {name}")
        if not torch.equal(payload["plan_timesteps"], expected_plans) or not torch.equal(
            payload["plan_lengths"], expected_lengths
        ):
            raise ValueError("AdaLN cache timestep plans do not match the declared schedule")
        self.manifest = manifest
        self.projection_names = projection_names(arch.num_layers)
        # Index the validated CPU payload once. Runtime prepare() already hashes
        # the actual embedding, so lookup needs no per-plan device comparisons.
        self._embedding_plans = {
            tensor_digest(payload["time_embeddings"][index, :count]): index
            for index, count in enumerate(expected_lengths.tolist())
        }
        for name, value in payload.items():
            self.register_buffer(name, value, persistent=False)

    def bind_adapter(self, adapter_sha256: str | None) -> None:
        if adapter_sha256 != self.manifest["adapter_sha256"]:
            raise ValueError("AdaLN cache adapter mismatch; rebuild for the active fixed adapter")
        self._adapter_bound = True

    def verify_weight(self, name: str, weight: torch.Tensor) -> None:
        if name not in self.manifest["weights"]:
            return
        if self._ready or name in self._verified:
            raise ValueError(f"AdaLN input was loaded more than once: {name}")
        if tensor_digest(weight) != self.manifest["weights"][name]:
            raise ValueError(f"AdaLN cache effective weight mismatch: {name}")
        self._verified.add(name)

    def finish_loading(self, device: torch.device) -> None:
        if not self._adapter_bound:
            raise ValueError("AdaLN cache requires the active adapter identity before loading")
        missing = input_names(self.arch.num_layers) - self._verified
        if missing:
            raise ValueError(f"Missing AdaLN cache source weights: {sorted(missing)}")
        if math_identity(device) != self.manifest["math"]:
            raise ValueError("AdaLN cache numerical environment mismatch; rebuild on the serving configuration")
        self.to(device=device)
        self._ready = True

    def check_request(
        self,
        *,
        mode: str,
        num_steps: int,
        base_schedule: Sequence[float] | None,
        flow_shift: float,
        audio_flow_shift: float,
    ) -> None:
        contract = schedule_contract(
            mode=mode,
            num_steps=num_steps,
            base_schedule=base_schedule,
            flow_shift=flow_shift,
            audio_flow_shift=audio_flow_shift,
        )
        if contract != self.manifest["schedule"]:
            raise ValueError("AdaLN cache request schedule/task mismatch; rebuild or disable the cache")

    def lookup(self, timesteps: torch.Tensor) -> tuple[tuple[tuple[torch.Tensor, ...], ...], tuple[torch.Tensor, ...]]:
        if not self._ready:
            raise RuntimeError("AdaLN cache has not verified its source weights")
        if timesteps.dtype != torch.float32:
            raise ValueError("AdaLN cache requires exact FP32 timesteps")
        values = timesteps.reshape(-1).to(self.plan_timesteps.device)
        count = values.numel()
        if not 0 < count <= self.plan_timesteps.shape[1]:
            raise ValueError("AdaLN cache does not cover this timestep plan")
        matches = self.plan_lengths.eq(count) & self.plan_timesteps[:, :count].eq(values).all(dim=1)
        if not bool(matches.any()):
            raise ValueError("AdaLN cache does not cover this timestep plan")
        index = matches.to(torch.int64).argmax()
        blocks = self.block_params.permute(2, 0, 1, 3)[:, index, :count]
        blocks = blocks.reshape(self.arch.num_layers, -1, 6, self.arch.hidden_size)
        final = self.final_params[index, :count].reshape(-1, 2, self.arch.hidden_size)
        return tuple(tuple(layer.unbind(1)) for layer in blocks), tuple(final.unbind(1))


@torch.inference_mode()
def build_cache(
    arch: MiniMaxH3DiTArchConfig,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    contract: dict[str, Any],
    model_variant: str,
    adapter_sha256: str | None,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Stream one projection at a time; do not instantiate the full DiT.

    The four time-embedder tensors must precede the AdaLN projections. Callers
    fuse any fixed adapter before supplying this stream, just like serving.
    """
    from .minimax_h3_transformer import MiniMaxH3TimeEmbedder

    contract = schedule_contract(**contract)
    plans = timestep_plans(contract)
    width = max(len(plan) for plan in plans)
    payload = {
        "plan_timesteps": torch.zeros((len(plans), width), dtype=torch.float32),
        "plan_lengths": torch.tensor([len(plan) for plan in plans], dtype=torch.int64),
        "block_params": torch.zeros((len(plans), width, arch.num_layers, 18 * arch.hidden_size), dtype=torch.bfloat16),
        "final_params": torch.zeros((len(plans), width, 2 * arch.hidden_size), dtype=torch.bfloat16),
        "time_embeddings": torch.zeros((len(plans), width, arch.time_embed_dim), dtype=torch.float32),
    }
    for i, plan in enumerate(plans):
        payload["plan_timesteps"][i, : len(plan)] = plan

    # Use the runtime embedding implementation, including FP32 boundaries. A
    # lightweight module supplies ordinary Linear wrappers with TP1 semantics.
    class Linear(nn.Linear):
        def forward(self, x):
            return super().forward(x), None

    embedder = MiniMaxH3TimeEmbedder.__new__(MiniMaxH3TimeEmbedder)
    nn.Module.__init__(embedder)
    embedder.frequency_embedding_size = arch.timestep_input_dim
    embedder.proj_in = Linear(arch.timestep_input_dim, arch.time_embed_hidden_size, device=device, dtype=torch.float32)
    embedder.proj_out = Linear(arch.time_embed_hidden_size, arch.time_embed_dim, device=device, dtype=torch.float32)
    fingerprints: dict[str, str] = {}
    pending: dict[str, torch.Tensor] = {}
    inputs: list[torch.Tensor] | None = None
    for name, weight in weights:
        if name not in input_names(arch.num_layers) or name in fingerprints:
            raise ValueError(f"Unexpected or duplicate AdaLN builder input: {name}")
        dtype = torch.float32 if name.startswith("time_embedder.") else torch.bfloat16
        if weight.dtype != dtype or not bool(torch.isfinite(weight).all()):
            raise ValueError(f"Invalid AdaLN builder input dtype/values: {name}")
        fingerprints[name] = tensor_digest(weight)
        if name.startswith("time_embedder."):
            target = dict(embedder.named_parameters())[name.removeprefix("time_embedder.")]
            if weight.shape != target.shape:
                raise ValueError(f"Invalid AdaLN time embedding shape: {name}")
            target.copy_(weight)
            continue
        if inputs is None:
            if len([key for key in fingerprints if key.startswith("time_embedder.")]) != 4:
                raise ValueError("Supply all four time embedding weights before the AdaLN projections")
            embeddings = [embedder(plan.to(device)) for plan in plans]
            for index, embedding in enumerate(embeddings):
                payload["time_embeddings"][index, : len(embedding)].copy_(embedding.cpu())
            inputs = [nn.functional.silu(embedding).to(torch.bfloat16) for embedding in embeddings]
        pending[name] = weight.to(device)
        prefix = name.rsplit(".", 1)[0]
        if f"{prefix}.weight" not in pending or f"{prefix}.bias" not in pending:
            continue
        w, bias = pending.pop(f"{prefix}.weight"), pending.pop(f"{prefix}.bias")
        is_final = prefix.startswith("final_layer.")
        out_dim = (2 if is_final else 18) * arch.hidden_size
        if w.shape != (out_dim, arch.time_embed_dim) or bias.shape != (out_dim,):
            raise ValueError(f"Invalid AdaLN projection shape: {prefix}")
        for i, x in enumerate(inputs):
            result = nn.functional.linear(x, w, bias).cpu()
            if is_final:
                payload["final_params"][i, : len(x)].copy_(result)
            else:
                payload["block_params"][i, : len(x), int(prefix.split(".")[1])].copy_(result)
        del w, bias
    if set(fingerprints) != input_names(arch.num_layers) or pending:
        raise ValueError("Incomplete AdaLN builder input weights")
    if any(not bool(torch.isfinite(value).all()) for value in payload.values()):
        raise ValueError("Non-finite AdaLN builder output")
    manifest = dict(
        architecture=architecture(arch),
        model_variant=model_variant,
        schedule=contract,
        adapter_sha256=adapter_sha256,
        weights=fingerprints,
        payload={name: tensor_digest(value) for name, value in payload.items()},
        math=math_identity(device),
    )
    return payload, manifest

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Sampling and the checkpoint contract adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).
"""Checkpoint contract, stage resolution, LoRA adapter, and SGF+ writer helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .quantization import install_merged_fake_quant

EULER_DEFAULT_STEPS = 29
EULER_MAX_STEPS = 64
SGF_STEPS = 4
SAMPLERS = ("euler", "sgf")


@dataclass(frozen=True)
class StageSpec:
    stage: str
    sampler: str
    steps: int
    final: bool
    writer: bool
    trained_history: str

    @property
    def fresh_noise(self) -> bool:
        return self.sampler == "sgf"

    def describe(self) -> str:
        return (
            f"stage {self.stage}: {self.sampler} sampler, {self.steps} steps, "
            f"{'final' if self.final else 'course'} stage" + (", SGF+ writer" if self.writer else "")
        )


STAGES = {
    "2": StageSpec("2", "euler", EULER_DEFAULT_STEPS, final=False, writer=False, trained_history="gt"),
    "3": StageSpec("3", "euler", EULER_DEFAULT_STEPS, final=False, writer=False, trained_history="gt"),
    "4": StageSpec("4", "sgf", SGF_STEPS, final=False, writer=False, trained_history="gt"),
    "5": StageSpec("5", "sgf", SGF_STEPS, final=True, writer=False, trained_history="self"),
    "6": StageSpec("6", "sgf", SGF_STEPS, final=True, writer=True, trained_history="self"),
    "1r": StageSpec("1r", "sgf", SGF_STEPS, final=True, writer=False, trained_history="self"),
}


def from_adapter(adapter: Any) -> StageSpec:
    if adapter is None:
        return STAGES["5"]
    kind = getattr(adapter, "kind", None)
    if kind == "stage4":
        return STAGES["4"]
    if kind == "stage2":
        return STAGES["6"] if getattr(adapter, "sgf_plus", None) is not None else STAGES["5"]
    if kind == "stage1r":
        return STAGES["1r"]
    raise ValueError(f"unknown SparkStreamer checkpoint kind {kind!r}")


def _check_adapter(spec: StageSpec, adapter: Any) -> None:
    if adapter is None:
        if spec.stage == "5":
            return
        raise ValueError(
            f"sparkstreamer_stage={spec.stage} needs a checkpoint manifest that names its stage; "
            "a pre-merged transformer is stage 5 only"
        )
    kind = getattr(adapter, "kind", None)
    rola = getattr(adapter, "rola_contract", None) is not None
    sgf_plus = getattr(adapter, "sgf_plus", None) is not None
    if spec.stage in ("2", "3", "1r"):
        if kind != "stage1r":
            raise ValueError(
                f"sparkstreamer_stage={spec.stage} needs a teacher-forcing segmented checkpoint, got {kind}"
            )
    elif spec.stage == "4":
        if kind != "stage4":
            raise ValueError(f"sparkstreamer_stage=4 needs a causal-consistency checkpoint, got {kind}")
    else:
        if kind != "stage2":
            raise ValueError(f"sparkstreamer_stage={spec.stage} needs an SGF checkpoint, got {kind}")
    if spec.stage == "2" and rola:
        raise ValueError("sparkstreamer_stage=2 is the dense stage; this checkpoint trained RoLA (stage 3 or Stage1-R)")
    if spec.stage in ("3", "4") and not rola:
        raise ValueError(f"sparkstreamer_stage={spec.stage} trained RoLA; this checkpoint has no RoLA tensors")
    if spec.stage == "6" and not sgf_plus:
        raise ValueError("sparkstreamer_stage=6 needs a checkpoint that carries its writer (model.sgf_plus)")
    if spec.stage == "5" and sgf_plus:
        raise ValueError("this checkpoint is SGF+ (model.sgf_plus); use sparkstreamer_stage=6")


def _steps(steps: int, spec: StageSpec) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError(f"SparkStreamer steps must be an integer, got {steps!r}")
    if spec.sampler == "sgf":
        if steps != SGF_STEPS:
            raise ValueError(
                f"stage {spec.stage} samples with the four-step SGF sampler it was trained for; steps must be 4"
            )
        return steps
    if not 2 <= steps <= EULER_MAX_STEPS:
        raise ValueError(f"an Euler stage takes 2-{EULER_MAX_STEPS} steps per chunk, got {steps}")
    return steps


def resolve(stage: str | None = None, *, steps: int | None = None, adapter: Any = None) -> StageSpec:
    stage = "" if stage is None else str(stage).strip()
    if stage in ("", "auto"):
        spec = from_adapter(adapter)
    else:
        if stage not in STAGES:
            raise ValueError(f"sparkstreamer_stage must be one of {list(STAGES)} or auto, got {stage!r}")
        spec = STAGES[stage]
        _check_adapter(spec, adapter)
    if steps is not None:
        spec = replace(spec, steps=_steps(steps, spec))
    return spec


SGF_PLUS_WRITER_SCHEMA = "sparkstreamer.sgfplus-writer.v1"

_WRITING: ContextVar[bool] = ContextVar("sparkstreamer_writing", default=False)


def is_writing() -> bool:
    return _WRITING.get()


@contextlib.contextmanager
def writing(enabled: bool) -> Iterator[None]:
    token = _WRITING.set(bool(enabled))
    try:
        yield
    finally:
        _WRITING.reset(token)


def build_correction(
    denoiser: Mapping[str, torch.Tensor], writer: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, A_c in writer.items():
        if not key.endswith(".lora_A.weight"):
            continue
        target = key[: -len(".lora_A.weight")]
        A_d = denoiser[key]
        B_c = writer[f"{target}.lora_B.weight"]
        B_d = denoiser[f"{target}.lora_B.weight"]
        if A_c.shape != A_d.shape or B_c.shape != B_d.shape:
            raise ValueError(
                f"SGF+ adapter shapes differ at {target}: writer {tuple(A_c.shape)} vs denoiser {tuple(A_d.shape)}"
            )
        out[f"{target}.lora_A.weight"] = torch.cat((A_c, A_d), dim=0)
        out[f"{target}.lora_B.weight"] = torch.cat((B_c, -B_d), dim=1)
    return out


def load_writer_correction(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from safetensors.torch import load_file

    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != SGF_PLUS_WRITER_SCHEMA:
        raise ValueError(f"unsupported SGF+ writer schema {manifest.get('schema')!r}")
    if not isinstance(manifest.get("rank"), int) or manifest["rank"] < 1:
        raise ValueError("SGF+ writer manifest needs a positive integer rank")
    tensors = load_file(str(root / "writer_correction.safetensors"), device="cpu")
    return tensors, manifest


class _WriterSidecar(nn.Module):
    def __init__(self, factors: list[tuple[torch.Tensor, torch.Tensor]], scale: float, *, device: torch.device):
        super().__init__()
        self.count, self.scale = len(factors), scale
        # Frozen parameters rather than buffers: Module.to() rebinds a parameter's data in place but replaces
        # buffer objects, and the vLLM-Omni loader moves each quantized projection (this sidecar included) to
        # the device and back after load_weights, so block streaming would lose track of buffers.
        for index, (A, B) in enumerate(factors):
            for key, value in ((f"A{index}", A), (f"B{index}", B)):
                tensor = value.detach().to(device=device, dtype=torch.bfloat16).contiguous()
                self.register_parameter(key, nn.Parameter(tensor, requires_grad=False))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        buffers = self._parameters
        value = value.to(buffers["A0"].dtype)
        if self.count == 1:
            return F.linear(F.linear(value, buffers["A0"]), buffers["B0"]) * self.scale
        width = sum(buffers[f"B{index}"].shape[0] for index in range(self.count))
        out = value.new_empty((*value.shape[:-1], width))
        offset = 0
        for index in range(self.count):
            A, B = buffers[f"A{index}"], buffers[f"B{index}"]
            stop = offset + B.shape[0]
            out[..., offset:stop] = F.linear(F.linear(value, A), B)
            offset = stop
        return out * self.scale


def _writer_hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
    if not _WRITING.get():
        return output
    base = output[0] if isinstance(output, tuple) else output
    delta = module.sparkstreamer_writer(inputs[0])
    if delta.dtype != base.dtype:
        delta = delta.to(base.dtype)
    result = base + delta
    return (result, *output[1:]) if isinstance(output, tuple) else result


def _shard(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    weight: torch.Tensor,
    in_features: int,
    blocks: list[int],
    aggregate_out: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_local, in_local = int(weight.shape[0]), int(weight.shape[1])
    if (out_local, in_local) == (aggregate_out, in_features):
        return lora_a, lora_b
    if in_local == in_features and out_local * tp_size == aggregate_out:
        parts, offset = [], 0
        for width in blocks:
            local = width // tp_size
            parts.append(lora_b[offset + tp_rank * local : offset + (tp_rank + 1) * local])
            offset += width
        return lora_a, torch.cat(parts, 0).contiguous()
    if out_local == aggregate_out and in_local * tp_size == in_features:
        return lora_a[:, tp_rank * in_local : (tp_rank + 1) * in_local].contiguous(), lora_b
    raise ValueError(
        f"SGF+ writer correction cannot shard a {tuple(weight.shape)} weight for a "
        f"{aggregate_out}x{in_features} module (blocks {blocks})"
    )


def install_writer_correction(
    transformer: nn.Module,
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
    *,
    host_blocks: int = 0,
) -> int:
    rank = int(manifest["rank"])
    alpha = int(manifest.get("alpha", rank))
    scale = alpha / rank
    tp_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    tp_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    try:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        tp_size, tp_rank = tp.world_size, tp.rank_in_group
    except (ImportError, AssertionError):
        pass

    modules = dict(transformer.named_modules())
    # install_block_offload stages the last host_blocks blocks on the host right after this; their writer factors
    # are built there so they never sit on the GPU during load (about 7.4 GiB for all 50 blocks at rank 384).
    total_blocks = len(getattr(transformer, "blocks", ()))
    host_prefixes = tuple(f"blocks.{index}." for index in range(max(0, total_blocks - host_blocks), total_blocks))
    pending: dict[str, list[tuple[str, torch.Tensor, torch.Tensor, int, list[int]]]] = {}
    for prefix, count in BLOCK_COUNTS:
        for index in range(count):
            for suffix, (in_features, out_features) in TARGET_DIMS.items():
                target = f"{prefix}.{index}.{suffix}"
                key_a, key_b = f"{target}.lora_A.weight", f"{target}.lora_B.weight"
                if key_a not in tensors:
                    raise ValueError(f"SGF+ writer correction is missing {key_a}")
                A, B = tensors[key_a], tensors[key_b]
                if A.shape[0] != 2 * rank or B.shape[1] != 2 * rank:
                    raise ValueError(f"SGF+ writer rank differs at {target}: {tuple(A.shape)} / {tuple(B.shape)}")
                native = target.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.").replace(
                    "transformer_blocks.", "blocks."
                )
                slot = "plain"
                blocks = [out_features]
                if ".attn.to_" in native and native.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v"):
                    native, slot = native.rsplit(".", 1)
                    native += ".qkv_proj"
                elif native.endswith(".attn.to_out.0"):
                    native, slot = native.removesuffix(".to_out.0") + ".out_proj", "plain"
                elif native.endswith(".ff.net.0.proj"):
                    native, slot = native.removesuffix(".ff.net.0.proj") + ".mlp.fc1", "plain"
                    up, gate = B.chunk(2, 0)
                    B = torch.cat((gate, up), 0)
                    blocks = [out_features // 2, out_features // 2]
                elif native.endswith(".ff.net.2"):
                    native, slot = native.removesuffix(".ff.net.2") + ".mlp.fc2", "plain"
                else:
                    raise ValueError(f"unsupported SparkStreamer target: {target}")
                pending.setdefault(native, []).append((slot, A, B, out_features, blocks))

    installations = []
    for name, factors in pending.items():
        module = modules.get(name)
        weight = getattr(module, "weight", None)
        codes = getattr(module, "weight_codes", None)
        if isinstance(codes, torch.Tensor) and (not isinstance(weight, torch.Tensor) or weight.numel() == 0):
            # Packed MXFP8 projections (the packed merged export) carry weight_codes [out, in] instead of a
            # BF16 weight; the writer correction only needs the output/input sizes and the device.
            weight = codes
        if module is None or not isinstance(weight, torch.Tensor) or hasattr(module, "sparkstreamer_writer"):
            raise ValueError(f"SparkStreamer native projection missing or already corrected: {name}")
        factors.sort(key=lambda item: {"to_q": 0, "to_k": 1, "to_v": 2, "plain": 0}[item[0]])
        in_features = factors[0][1].shape[1]
        aggregate_out = sum(out for _, _, _, out, _ in factors)
        sharded = [
            _shard(A, B, weight, in_features, blocks, aggregate_out, tp_rank, tp_size)
            for _, A, B, _out, blocks in factors
        ]
        width = sum(B.shape[0] for _, B in sharded)
        if width != int(weight.shape[0]):
            raise ValueError(f"SGF+ writer correction covers {width} of {int(weight.shape[0])} output rows at {name}")
        device = torch.device("cpu") if host_blocks > 0 and name.startswith(host_prefixes) else weight.device
        installations.append((module, sharded, device))
    for module, factors, device in installations:
        module.add_module("sparkstreamer_writer", _WriterSidecar(factors, scale, device=device))
        module.register_forward_hook(_writer_hook)
    return len(installations)


LORA_RANK = 384
LORA_ALPHA = 384
TARGET_DIMS = {
    "attn.to_q": (5376, 7168),
    "attn.to_k": (5376, 7168),
    "attn.to_v": (5376, 7168),
    "attn.to_out.0": (7168, 5376),
    "ff.net.0.proj": (5376, 28672),
    "ff.net.2": (14336, 5376),
}
BLOCK_COUNTS = (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))
ROLA_LEAVES = ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")
_COMMON_CONTRACT = {
    "family": "minimax_h3",
    "camera_translation_transform": "logd4",
    "parameterization": "peft-lora-r384-alpha384",
    "objective": "flow_matching",
    "objective_variant": "data_ward_velocity",
}
_COMMON_EXTRAS = {"chunk_latents": 5, "window_chunks": 6, "rollout_latents": 50, "student_rope_mode": "sliding_local"}
CHECKPOINT_KINDS = {
    "stage2": (
        {**_COMMON_CONTRACT, "stage": "stage2", "causal_mode": "self_gradient_forcing"},
        {**_COMMON_EXTRAS, "target_latents": 47},
    ),
    "stage1r": (
        {**_COMMON_CONTRACT, "stage": "stage1", "causal_mode": "teacher_forcing"},
        {**_COMMON_EXTRAS, "target_latents": 45, "stage1_attention": "segmented"},
    ),
    "stage4": (
        {
            **_COMMON_CONTRACT,
            "stage": "stage1",
            "causal_mode": "teacher_forcing",
            "objective": "causal_cd",
        },
        {**_COMMON_EXTRAS, "target_latents": 45, "stage1_attention": "segmented"},
    ),
}

CHECKPOINT_KIND_NAMES = {
    "stage2": "Stage2 SGF",
    "stage1r": "Stage1-R",
    "stage4": "Stage4 causal-consistency",
}


@dataclass(frozen=True)
class Stage2Adapter:
    tensors: Mapping[str, torch.Tensor]
    manifest: Mapping[str, Any]
    step: int
    rank: int = LORA_RANK
    alpha: int = LORA_ALPHA
    kind: str = "stage2"
    rola: Mapping[str, torch.Tensor] | None = None
    rola_contract: Mapping[str, Any] | None = None
    relay_steps: int = 0
    weights: str = "ema"
    audio_layout: str = "prefix"
    audio_lag_latents: int = 0
    audio_window_rule: str = "time_trim"
    writer_tensors: Mapping[str, torch.Tensor] | None = None
    writer_rola: Mapping[str, torch.Tensor] | None = None
    sgf_plus: Mapping[str, Any] | None = None
    qat: Mapping[str, Any] | None = None


WEIGHT_SOURCES = ("ema", "live")


CROSSDISTILL_SAMPLER_VERSIONS = ("h3-crossdistill.v1",)


def _relay_steps(extras: Mapping[str, Any], kind: str) -> int:
    sampler = extras.get("stage2_sampler")
    if sampler is None:
        return 0
    if (
        kind != "stage2"
        or not isinstance(sampler, Mapping)
        or sampler.get("version") not in CROSSDISTILL_SAMPLER_VERSIONS
        or sampler.get("relay") != "deterministic"
        or type(sampler.get("relay_steps")) is not int
        or not 1 <= sampler["relay_steps"] <= 3
    ):
        raise ValueError(f"unsupported SparkStreamer Stage2 sampler: {sampler!r}")
    return sampler["relay_steps"]


def canonical_lora_key(key: str) -> str:
    parts = [part for part in key.split(".") if part not in {"_fsdp_wrapped_module", "_checkpoint_wrapped_module"}]
    key = (
        ".".join(parts)
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight")
    )
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    return key


def _expected_targets() -> dict[str, tuple[int, int]]:
    return {
        f"{prefix}.{index}.{suffix}": dims
        for prefix, count in BLOCK_COUNTS
        for index in range(count)
        for suffix, dims in TARGET_DIMS.items()
    }


def _validate_tensors(values: Mapping[str, Any], *, rank: int) -> dict[str, torch.Tensor]:
    canonical: dict[str, torch.Tensor] = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise ValueError("SparkStreamer EMA tensor keys must be strings")
        key = canonical_lora_key(key)
        if key in canonical:
            raise ValueError(f"duplicate canonical SparkStreamer adapter tensor: {key}")
        canonical[key] = value
    expected = {
        f"{target}.lora_{side}.weight": ((rank, dims[0]) if side == "A" else (dims[1], rank))
        for target, dims in _expected_targets().items()
        for side in ("A", "B")
    }
    if canonical.keys() != expected.keys():
        missing, extra = sorted(expected.keys() - canonical.keys()), sorted(canonical.keys() - expected.keys())
        raise ValueError(f"SparkStreamer adapter tensor set differs: missing={missing[:3]}, unexpected={extra[:3]}")
    for key, shape in expected.items():
        value = canonical[key]
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError(f"SparkStreamer adapter tensor descriptor differs: {key}, expected={shape}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite SparkStreamer adapter tensor: {key}")
    return canonical


def _validate_manifest(
    root: Path,
    manifest: Mapping[str, Any],
    complete: Mapping[str, Any],
    *,
    kinds: tuple[str, ...] = ("stage2",),
    component: str = "ema.pt",
) -> tuple[int, str]:
    if (
        manifest.get("schema") != "sparkstreamer.checkpoint.v2"
        or complete.get("schema") != "sparkstreamer.checkpoint-complete.v2"
    ):
        raise ValueError("unsupported SparkStreamer checkpoint manifest/COMPLETE schemas")
    if complete.get("manifest_digest") != hashlib.blake2s((root / "checkpoint-manifest.json").read_bytes()).hexdigest():
        raise ValueError("SparkStreamer checkpoint manifest digest differs from COMPLETE")
    step = manifest.get("step")
    if type(step) is not int or step < 0 or complete.get("step") != step:
        raise ValueError("SparkStreamer checkpoint step differs between manifest and COMPLETE")
    contract = manifest.get("contract", {})
    kind = next(
        (
            name
            for name in kinds
            if isinstance(contract, Mapping)
            and all(contract.get(key) == value for key, value in CHECKPOINT_KINDS[name][0].items())
        ),
        None,
    )
    if kind is None:
        accepted = " or ".join(CHECKPOINT_KIND_NAMES[name] for name in kinds)
        raise ValueError(f"SparkStreamer requires a {accepted} data-ward-flow LoRA-384/logd4 checkpoint")
    extras = contract.get("extras", {})
    required_extra = CHECKPOINT_KINDS[kind][1]
    if not isinstance(extras, Mapping) or any(extras.get(key) != value for key, value in required_extra.items()):
        raise ValueError("SparkStreamer checkpoint causal geometry or RoPE mode differs")
    profile = extras.get("encoder_profile", {})
    if not isinstance(profile, Mapping) or tuple(profile.get(k) for k in ("pixel_frames", "height", "width")) != (
        158,
        768,
        1344,
    ):
        raise ValueError("SparkStreamer checkpoint encoder geometry differs")
    files = manifest.get("files", [])
    records = {entry.get("path"): entry for entry in files if isinstance(entry, Mapping)}
    record = records.get(component)
    if (
        len(records) != len(files)
        or record is None
        or type(record.get("size")) is not int
        or record["size"] != (root / component).stat().st_size
    ):
        what = "EMA" if component == "ema.pt" else "live adapter"
        raise ValueError(f"SparkStreamer manifest lacks the intact {what} component ({component})")
    return step, kind


def load_stage2_adapter(root: str | Path, *, expected_step: int | None = None, weights: str = "ema") -> Stage2Adapter:
    return _load_adapter(root, expected_step=expected_step, kinds=("stage2",), weights=weights)


def load_sparkar_adapter(root: str | Path, *, expected_step: int | None = None, weights: str = "ema") -> Stage2Adapter:
    return _load_adapter(root, expected_step=expected_step, kinds=("stage2", "stage1r", "stage4"), weights=weights)


def _load_adapter(
    root: str | Path, *, expected_step: int | None, kinds: tuple[str, ...], weights: str = "ema"
) -> Stage2Adapter:
    if weights not in WEIGHT_SOURCES:
        raise ValueError(f"SparkStreamer checkpoint weights must be one of {list(WEIGHT_SOURCES)}, got {weights!r}")
    component = "ema.pt" if weights == "ema" else "adapter.pt"
    root = Path(root)
    if not root.is_dir() or any(
        not (root / name).is_file() for name in ("COMPLETE.json", "checkpoint-manifest.json", component)
    ):
        raise ValueError(f"incomplete SparkStreamer checkpoint (needs {component}): {root}")
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    complete = json.loads((root / "COMPLETE.json").read_text())
    if not isinstance(manifest, Mapping) or not isinstance(complete, Mapping):
        raise ValueError("SparkStreamer manifest and COMPLETE must be JSON objects")
    step, kind = _validate_manifest(root, manifest, complete, kinds=kinds, component=component)
    if expected_step is not None and step != expected_step:
        raise ValueError(f"SparkStreamer checkpoint step={step}, expected={expected_step}")
    extras = manifest["contract"]["extras"]
    sgf_plus = extras.get("sgf_plus")
    if sgf_plus is not None:
        sgf_config = sgf_plus.get("config") if isinstance(sgf_plus, Mapping) else None
        if (
            not isinstance(sgf_config, Mapping)
            or sgf_plus.get("version") != "h3-sgf-plus.v1"
            or sgf_config.get("condition_role", "per_role") != "per_role"
            or not isinstance(sgf_config.get("split_rola", True), bool)
        ):
            raise ValueError(f"unsupported SGF+ checkpoint contract: {sgf_plus!r} (per_role only)")
    qat = extras.get("qat")
    if qat is not None and (not isinstance(qat, Mapping) or not isinstance(qat.get("config"), Mapping)):
        raise ValueError(f"QAT-trained checkpoint with an unreadable contract extras.qat: {qat!r}")
    payload = torch.load(root / component, map_location="cpu", weights_only=True, mmap=True)
    if weights == "ema":
        if payload is None:
            raise ValueError(
                "SparkStreamer checkpoint has no EMA yet (saved before checkpoint.ema.start_step); use weights=live"
            )
        if (
            not isinstance(payload, Mapping)
            or payload.get("schema") != "sparkstreamer.minimax-h3-ema.v1"
            or not isinstance(payload.get("shadow"), Mapping)
        ):
            raise ValueError("SparkStreamer checkpoint has no compatible EMA shadow")
        shadow = payload["shadow"]
    else:
        if not isinstance(payload, Mapping) or not isinstance(payload.get("state"), Mapping):
            raise ValueError("SparkStreamer checkpoint has no compatible live adapter state (adapter.pt)")
        shadow = payload["state"]
    profile = extras.get("training_profile") or {}
    audio_layout = profile.get("audio_layout", "prefix") if isinstance(profile, Mapping) else "prefix"
    if audio_layout not in ("prefix", "chunk_causal"):
        raise ValueError(f"unsupported SparkStreamer audio layout: {audio_layout!r}")
    audio_lag = int(profile.get("audio_lag_latents", 0) or 0) if isinstance(profile, Mapping) else 0
    window_rule = str(profile.get("audio_window_rule", "time_trim")) if isinstance(profile, Mapping) else "time_trim"
    if audio_layout == "chunk_causal":
        if audio_lag < 0 or window_rule not in ("time_trim", "none"):
            raise ValueError(f"unsupported SparkStreamer chunk-causal audio: lag={audio_lag}, window={window_rule!r}")
        if profile.get("audio_tail", "drop") != "drop":
            raise ValueError(f"unsupported SparkStreamer audio tail: {profile.get('audio_tail')!r}")
    rola_contract = manifest["contract"]["extras"].get("rola")
    if rola_contract is None:
        rola = None
    else:
        if not isinstance(rola_contract, Mapping) or not isinstance(rola_contract.get("config"), Mapping):
            raise ValueError("SparkStreamer RoLA contract must name its version and config")
        rola = _rola_state(shadow)
    writer_tensors = writer_rola = None
    if sgf_plus is not None:
        writer = {
            canonical_lora_key(key)
            .replace(".lora_A.context.weight", ".lora_A.weight")
            .replace(".lora_B.context.weight", ".lora_B.weight"): value
            for key, value in shadow.items()
            if canonical_lora_key(key).endswith((".lora_A.context.weight", ".lora_B.context.weight"))
        }
        writer_tensors = _validate_tensors(writer, rank=LORA_RANK)
        context_rola = {
            canonical_lora_key(key).replace(".attn.rola_context.", ".attn.rola."): value
            for key, value in shadow.items()
            if ".attn.rola_context." in canonical_lora_key(key)
        }
        if sgf_plus["config"].get("split_rola", True) and rola is not None:
            if not context_rola:
                raise ValueError("SGF+ split_rola checkpoint has no writer RoLA (attn.rola_context)")
            writer_rola = {
                name.replace(".attn.rola.", ".attn.rola_context."): value
                for name, value in _rola_state(context_rola).items()
            }
        elif context_rola:
            raise ValueError("SGF+ checkpoint carries a writer RoLA but no split_rola RoLA contract")
        shadow = {
            key: value
            for key, value in shadow.items()
            if not canonical_lora_key(key).endswith((".lora_A.context.weight", ".lora_B.context.weight"))
            and ".attn.rola_context." not in canonical_lora_key(key)
        }
    lora = {key: value for key, value in shadow.items() if ".attn.rola." not in canonical_lora_key(key)}
    if rola is None and len(lora) != len(shadow):
        raise ValueError("SparkStreamer checkpoint has RoLA tensors but no RoLA contract")
    return Stage2Adapter(
        _validate_tensors(lora, rank=LORA_RANK),
        manifest,
        step,
        LORA_RANK,
        LORA_ALPHA,
        kind=kind,
        rola=rola,
        rola_contract=rola_contract if rola is not None else None,
        relay_steps=_relay_steps(manifest["contract"]["extras"], kind),
        weights=weights,
        audio_layout=audio_layout,
        audio_lag_latents=audio_lag,
        audio_window_rule=window_rule,
        writer_tensors=writer_tensors,
        writer_rola=writer_rola,
        sgf_plus=sgf_plus,
        qat=None if qat is None else dict(qat["config"]),
    )


_ROLA_MODEL_CONFIG = (
    ("topk_ratio", "sparkstreamer_rola_topk_ratio"),
    ("rank", "sparkstreamer_rola_rank"),
    ("block_size", "sparkstreamer_rola_block_size"),
    ("force_current_block", "sparkstreamer_rola_force_current_block"),
    ("dense_chunks", "sparkstreamer_rola_dense_chunks"),
)


def trained_rola_model_config(config: Mapping[str, Any], adapter: Stage2Adapter) -> dict[str, Any]:
    config = dict(config)
    if adapter.rola_contract is None:
        return config
    trained = adapter.rola_contract["config"]
    config.setdefault("sparkstreamer_rola_enabled", True)
    for key, name in _ROLA_MODEL_CONFIG:
        if key in trained:
            config.setdefault(name, trained[key])
    config.setdefault("sparkstreamer_rola_fallback", "error")
    return config


def require_supported_audio(adapter: Stage2Adapter) -> None:
    if adapter.audio_layout == "chunk_causal":
        raise NotImplementedError(
            "chunk-causal AV checkpoint (training_profile.audio_layout=chunk_causal): the vLLM SparkStreamer "
            "pipeline does not generate audio per chunk yet; it would run with fixed silence"
        )


def _rola_state(values: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    blocks = dict(BLOCK_COUNTS)["transformer_blocks"]
    for key, value in values.items():
        canonical = canonical_lora_key(key)
        if ".attn.rola." not in canonical:
            continue
        prefix, _, leaf = canonical.partition(".attn.rola.")
        index = prefix.removeprefix("transformer_blocks.")
        if not prefix.startswith("transformer_blocks.") or not index.isdigit() or leaf not in ROLA_LEAVES:
            raise ValueError(f"unexpected SparkStreamer RoLA tensor: {key}")
        name = f"blocks.{int(index)}.attn.rola.{leaf}"
        if name in state:
            raise ValueError(f"duplicate canonical SparkStreamer RoLA tensor: {name}")
        if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite SparkStreamer RoLA tensor: {key}")
        state[name] = value
    expected = {f"blocks.{index}.attn.rola.{leaf}" for index in range(blocks) for leaf in ROLA_LEAVES}
    if state.keys() != expected:
        missing, extra = sorted(expected - state.keys()), sorted(state.keys() - expected)
        raise ValueError(f"SparkStreamer RoLA tensor set differs: missing={missing[:3]}, unexpected={extra[:3]}")
    return state


class _StaticLoRASidecar(nn.Module):
    def __init__(
        self,
        factors: list[tuple[torch.Tensor, torch.Tensor]],
        scale: float,
        *,
        device: torch.device,
        reduce_partial: bool = False,
    ):
        super().__init__()
        self.count, self.scale, self.reduce_partial = len(factors), scale, reduce_partial
        if reduce_partial and self.count != 1:
            raise ValueError("a row-parallel LoRA sidecar has exactly one factor pair")
        for index, (A, B) in enumerate(factors):
            for key, value in ((f"A{index}", A), (f"B{index}", B)):
                tensor = value.detach().to(device=device, dtype=torch.bfloat16).contiguous()
                self.register_parameter(key, nn.Parameter(tensor, requires_grad=False))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        buffers = self._parameters
        value = value.to(buffers["A0"].dtype)
        if self.reduce_partial:
            from vllm.distributed import tensor_model_parallel_all_reduce

            partial = tensor_model_parallel_all_reduce(F.linear(value, buffers["A0"]).float())
            return F.linear(partial.to(value.dtype), buffers["B0"]) * self.scale
        if self.count == 1:
            return F.linear(F.linear(value, buffers["A0"]), buffers["B0"]) * self.scale
        width = sum(buffers[f"B{index}"].shape[0] for index in range(self.count))
        out = value.new_empty((*value.shape[:-1], width))
        offset = 0
        for index in range(self.count):
            A, B = buffers[f"A{index}"], buffers[f"B{index}"]
            stop = offset + B.shape[0]
            out[..., offset:stop] = F.linear(F.linear(value, A), B) * self.scale
            offset = stop
        return out


def _sidecar_forward(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
    base = output[0] if isinstance(output, tuple) else output
    lora = module._modules["sparkstreamer_lora"]
    writer = module._modules.get("sparkstreamer_lora_writer")
    if writer is not None and is_writing():
        lora = writer
    delta = lora(inputs[0])
    if delta.dtype != base.dtype:
        delta = delta.to(base.dtype)
    result = base + delta
    return (result, *output[1:]) if isinstance(output, tuple) else result


def _stash_writer_input(module: nn.Module, args: tuple[Any, ...]) -> None:
    if is_writing():
        module.__dict__["_sparkar_writer_input"] = args[0]


def _writer_correction_forward(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
    source = module.__dict__.pop("_sparkar_writer_input", None)
    if source is None:
        return output
    base = output[0] if isinstance(output, tuple) else output
    delta = module._modules["sparkstreamer_lora_writer"](source)
    if delta.dtype != base.dtype:
        delta = delta.to(base.dtype)
    result = base + delta
    return (result, *output[1:]) if isinstance(output, tuple) else result


def install_static_adapter(
    transformer: nn.Module, adapter: Stage2Adapter, *, quant: Any = None, pack: bool = False
) -> dict[str, int]:
    installations = _sidecar_installations(transformer, adapter.tensors, adapter.rank, attribute="sparkstreamer_lora")
    writer = None
    if adapter.writer_tensors is not None:
        writer = _sidecar_installations(
            transformer, adapter.writer_tensors, adapter.rank, attribute="sparkstreamer_lora_writer"
        )
        if [entry[0] for entry in writer] != [entry[0] for entry in installations]:
            raise ValueError("SGF+ writer adapter targets differ from the denoiser's")
    scale = adapter.alpha / adapter.rank
    selected = []
    for entry in installations:
        targets = entry[4]
        picks = {quant.selects(target) for target in targets} if quant is not None else {False}
        if len(picks) != 1:
            raise ValueError(f"quantization must select all or none of the fused projection's targets {targets}")
        selected.append(picks.pop())
    summary: dict[str, int] = {"sidecar": 0}
    for index, ((module, factors, device, reduce_partial, targets), quantize) in enumerate(
        zip(installations, selected)
    ):
        writer_factors = writer[index][1] if writer is not None else None
        if quantize:
            if writer_factors is not None:
                correction = [
                    (torch.cat((A_w, A_d), 0), torch.cat((B_w, -B_d), 1))
                    for (A_w, B_w), (A_d, B_d) in zip(writer_factors, factors)
                ]
            label = install_merged_fake_quant(
                module, list(targets), factors, quant, scale=scale, row_parallel=reduce_partial, pack=pack
            )
            summary[label] = summary.get(label, 0) + 1
            if writer_factors is not None:
                module.add_module(
                    "sparkstreamer_lora_writer",
                    _StaticLoRASidecar(correction, scale, device=device, reduce_partial=reduce_partial),
                )
                module.register_forward_pre_hook(_stash_writer_input, prepend=True)
                module.register_forward_hook(_writer_correction_forward)
                summary["writer_correction"] = summary.get("writer_correction", 0) + 1
            continue
        module.add_module(
            "sparkstreamer_lora", _StaticLoRASidecar(factors, scale, device=device, reduce_partial=reduce_partial)
        )
        module.register_forward_hook(_sidecar_forward)
        summary["sidecar"] += 1
        if writer_factors is not None:
            module.add_module(
                "sparkstreamer_lora_writer",
                _StaticLoRASidecar(writer_factors, scale, device=device, reduce_partial=reduce_partial),
            )
    return summary


def _shard_factors(
    name: str, module: nn.Module, factors: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], bool]:
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )

    tp_size = int(getattr(module, "tp_size", 1) or 1)
    if tp_size == 1:
        return factors, False
    rank = int(module.tp_rank)

    def rows(b_factor: torch.Tensor, local: int) -> torch.Tensor:
        if b_factor.shape[0] != local * tp_size:
            raise ValueError(
                f"SparkStreamer LoRA {name}: B has {b_factor.shape[0]} rows, expected {local} x tp {tp_size}"
            )
        return b_factor[rank * local : (rank + 1) * local]

    if isinstance(module, RowParallelLinear):
        if len(factors) != 1:
            raise ValueError(f"SparkStreamer LoRA {name}: a row-parallel projection has one factor pair")
        (A, B), width = factors[0], int(module.input_size_per_partition)
        if A.shape[1] != width * tp_size:
            raise ValueError(f"SparkStreamer LoRA {name}: A has {A.shape[1]} columns, expected {width} x tp {tp_size}")
        return [(A[:, rank * width : (rank + 1) * width], B)], True
    if isinstance(module, QKVParallelLinear):
        sizes = (
            module.num_heads * module.head_size,
            module.num_kv_heads * module.head_size,
            module.num_kv_heads * module.head_size,
        )
        if len(factors) != 3:
            raise ValueError(f"SparkStreamer LoRA {name}: QKV needs Q, K and V factors")
        return [(A, rows(B, local)) for (A, B), local in zip(factors, sizes)], False
    if isinstance(module, MergedColumnParallelLinear):
        if len(factors) != 1:
            raise ValueError(f"SparkStreamer LoRA {name}: a merged column projection has one factor pair")
        A, B = factors[0]
        parts, offset = [], 0
        for size in module.output_sizes:
            parts.append(rows(B[offset : offset + size], size // tp_size))
            offset += size
        if offset != B.shape[0]:
            raise ValueError(f"SparkStreamer LoRA {name}: B rows differ from the merged output sizes")
        return [(A, torch.cat(parts))], False
    if isinstance(module, ColumnParallelLinear):
        return [(A, rows(B, int(module.output_size_per_partition))) for A, B in factors], False
    raise ValueError(f"SparkStreamer LoRA {name}: tensor parallelism needs a vLLM parallel linear, got {type(module)}")


def _sidecar_installations(
    transformer: nn.Module, tensors: Mapping[str, Any], rank: int, *, attribute: str
) -> list[tuple[nn.Module, list[tuple[torch.Tensor, torch.Tensor]], torch.device, bool, tuple[str, ...]]]:
    values = _validate_tensors(tensors, rank=rank)
    modules = dict(transformer.named_modules())
    pending: dict[str, list[tuple[str, torch.Tensor, torch.Tensor, str]]] = {}
    for target in _expected_targets():
        native = target.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.").replace(
            "transformer_blocks.", "blocks."
        )
        A, B = (values[f"{target}.lora_{side}.weight"] for side in ("A", "B"))
        if ".attn.to_" in native and native.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v"):
            native, slot = native.rsplit(".", 1)
            native += ".qkv_proj"
        elif native.endswith(".attn.to_out.0"):
            native, slot = native.removesuffix(".to_out.0") + ".out_proj", "plain"
        elif native.endswith(".ff.net.0.proj"):
            native, slot = native.removesuffix(".ff.net.0.proj") + ".mlp.fc1", "plain"
            up, gate = B.chunk(2, 0)
            B = torch.cat((gate, up), 0)
        elif native.endswith(".ff.net.2"):
            native, slot = native.removesuffix(".ff.net.2") + ".mlp.fc2", "plain"
        else:
            raise ValueError(f"unsupported SparkStreamer native target: {target}")
        pending.setdefault(native, []).append((slot, A, B, target))
    installations = []
    for name, factors in pending.items():
        module = modules.get(name)
        weight = getattr(module, "weight", None)
        if module is None or not isinstance(weight, torch.Tensor) or hasattr(module, attribute):
            raise ValueError(f"SparkStreamer native projection missing or already adapted: {name}")
        factors.sort(key=lambda item: {"to_q": 0, "to_k": 1, "to_v": 2, "plain": 0}[item[0]])
        if name.endswith("qkv_proj") and [item[0] for item in factors] != ["to_q", "to_k", "to_v"]:
            raise ValueError(f"incomplete SparkStreamer native QKV target: {name}")
        local, reduce_partial = _shard_factors(name, module, [(A, B) for _, A, B, _ in factors])
        input_dims = {A.shape[1] for A, _ in local}
        expected_shape = (sum(B.shape[0] for _, B in local), local[0][0].shape[1])
        if weight.dtype != torch.bfloat16 or tuple(weight.shape) != expected_shape or len(input_dims) != 1:
            raise ValueError(
                f"SparkStreamer live adapter requires BF16 native projections matching the LoRA shapes: {name} "
                f"weight {tuple(weight.shape)} {weight.dtype}, LoRA {expected_shape}"
            )
        installations.append((module, local, weight.device, reduce_partial, tuple(item[3] for item in factors)))
    return installations

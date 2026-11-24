# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The ``wino`` VAE fast path: :class:`~.wino_vae.WinoVae` behind a loaded diffusers ``AutoencoderKLWan``.

``install_wino_vae`` builds a :class:`WinoVae` with the VAE's config that holds the VAE's own parameters (the
same ``nn.Parameter`` objects, no copy), so weight updates, device moves and offloading of the diffusers modules
reach it. The installed component's convolution weights are converted to channels-last in place, once (WinoVae's
layout; keeping the reference layout would cost either a second copy of the weights or a re-layout per call).

The diffusers VAE keeps its modules and its public API. Its ``_decode`` / ``_encode`` run through WinoVae for
every inference call except these, which keep the VAE's own path (on the channels-last weights, so within
tolerance of the reference rather than bit-identical):

* spatial tiling that the call would use (``use_tiling`` and a frame above the tile size): tiling is a memory
  setting WinoVae does not implement, and decoding the whole frame would ignore it;
* tile-parallel distributed execution (``vae_parallel_mode: tile``) and streamed chunk decode
  (``decode_with_chunks``), which WinoVae does not implement;
* autograd and ``torch.compile`` tracing.

Under ``vae_parallel_mode: spatial_shard_height`` / ``spatial_shard_width`` WinoVae itself is sharded over the
VAE group (:mod:`.sharding`), for decode and for encode. Decode keeps the repo's spatial-shard contract: rank 0 of
the group receives the video, the other ranks an empty placeholder. Encode returns the latents on every rank.

WinoVae needs bf16 weights and inputs on CUDA. It is not bit-identical to the reference: the Winograd transforms
and the fused normalizations round differently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers.models.autoencoders import AutoencoderKLWan
from diffusers.models.autoencoders.vae import DecoderOutput
from vllm.logger import init_logger

from vllm_omni.diffusion.vae_fast_path import VaeFastPathContext

logger = init_logger(__name__)

WINO_LEVEL = "wino"
COMPONENTS: tuple[str, ...] = ("decoder", "encoder")
_ATTR = "_vllm_omni_wino_vae"
# The diffusers modules each component's WinoVae path reads the weights of.
_COMPONENT_MODULES = {"decoder": ("decoder", "post_quant_conv"), "encoder": ("encoder", "quant_conv")}


@dataclass(frozen=True)
class WinoVaeReport:
    """What :func:`install_wino_vae` did for one component of one VAE."""

    component: str
    installed: bool
    reason: str | None = None


@dataclass
class _WinoState:
    model: Any
    components: set[str] = field(default_factory=set)
    # Convs whose weights were contiguous before the install (restored by uninstall_wino_vae).
    relaid: list[nn.Module] = field(default_factory=list)
    # The sharded model under spatial_shard_*, built on first use (a collective over the VAE group).
    sharding: Any = None


def _unsupported_reason(vae: nn.Module) -> str | None:
    if not isinstance(vae, AutoencoderKLWan):
        return f"{type(vae).__name__} is not an AutoencoderKLWan"
    param = next(vae.parameters(), None)
    if param is None:
        return "the VAE has no parameters"
    if param.dtype is not torch.bfloat16:
        return f"WinoVae runs in bf16; the VAE is {param.dtype}"
    if param.device.type != "cuda":
        return f"WinoVae runs on CUDA; the VAE is on {param.device.type}"
    from .wino_vae_kernels import kernels_available

    if not kernels_available():
        return "the CuTe DSL kernels (nvidia-cutlass-dsl, cuda-python) are unavailable"
    return None


def _build(vae: AutoencoderKLWan):
    """A WinoVae with ``vae``'s config whose parameters are ``vae``'s parameter objects."""
    from .wino_vae import WinoVae

    with torch.device("meta"):
        model = WinoVae(dict(vae.config))
    ours = dict(model.named_parameters())
    theirs = dict(vae.named_parameters())
    if ours.keys() != theirs.keys():
        missing = sorted(ours.keys() - theirs.keys())[:3]
        extra = sorted(theirs.keys() - ours.keys())[:3]
        raise ValueError(f"WinoVae and {type(vae).__name__} parameters differ: missing {missing}, extra {extra}")
    for name, param in theirs.items():
        module_name, _, attr = name.rpartition(".")
        module = model.get_submodule(module_name)
        if module._parameters[attr].shape != param.shape:
            raise ValueError(f"{name}: WinoVae has shape {tuple(module._parameters[attr].shape)}, not {param.shape}")
        module._parameters[attr] = param
    return model.eval()


def _to_channels_last(vae: AutoencoderKLWan, component: str, state: _WinoState) -> None:
    """Channels-last conv weights for ``component`` (WinoVae's layout), converted in place."""
    for root in _COMPONENT_MODULES[component]:
        module = getattr(vae, root, None)
        if module is None:
            continue
        for conv in module.modules():
            if isinstance(conv, nn.Conv3d):
                fmt = torch.channels_last_3d
            elif isinstance(conv, nn.Conv2d):
                fmt = torch.channels_last
            else:
                continue
            if not conv.weight.is_contiguous(memory_format=fmt):
                conv.to(memory_format=fmt)
                state.relaid.append(conv)


def _shard_split_dim(vae: AutoencoderKLWan) -> str | None:
    """``"height"`` / ``"width"`` when the VAE runs spatially sharded over a VAE group of more than one rank."""
    executor = getattr(vae, "distributed_executor", None)
    if executor is None or not dist.is_initialized() or int(executor.parallel_size) <= 1:
        return None
    mode = executor.parallel_mode
    if mode not in ("spatial_shard_height", "spatial_shard_width"):
        return None
    if int(executor.parallel_size) != dist.get_world_size(group=executor.group):
        return None
    return "height" if mode == "spatial_shard_height" else "width"


def _shard_mode_unservable(vae: AutoencoderKLWan) -> bool:
    """A spatial-shard mode the VAE group cannot shard (its size differs from ``vae_patch_parallel_size``): the
    VAE's own path decides (it warns and falls back to tile-parallel decode)."""
    executor = getattr(vae, "distributed_executor", None)
    return (
        executor is not None
        and str(executor.parallel_mode).startswith("spatial_shard")
        and int(executor.parallel_size) > 1
        and dist.is_initialized()
    )


def _tile_parallel(vae: AutoencoderKLWan) -> bool:
    executor = getattr(vae, "distributed_executor", None)
    if executor is None or getattr(executor, "parallel_mode", "tile") != "tile":
        return False
    is_distributed = getattr(vae, "is_distributed_enabled", None)
    return is_distributed is not None and bool(is_distributed())


def _tiled(vae: AutoencoderKLWan, x: torch.Tensor, component: str) -> bool:
    """Whether the VAE's own path would tile this call spatially."""
    if not getattr(vae, "use_tiling", False):
        return False
    height, width = x.shape[-2:]
    if component == "decoder":
        height, width = height * vae.spatial_compression_ratio, width * vae.spatial_compression_ratio
    return height > vae.tile_sample_min_height or width > vae.tile_sample_min_width


def _route(vae: AutoencoderKLWan, state: _WinoState, x: torch.Tensor, component: str) -> str:
    """``"reference"``, ``"sharded"`` or ``"wino"``: which path serves this call."""
    if torch.is_grad_enabled() or torch.compiler.is_compiling():
        return "reference"
    if x.ndim != 5 or x.dtype is not torch.bfloat16 or not x.is_cuda:
        return "reference"
    if component == "encoder" and (x.shape[2] - 1) % vae.config.scale_factor_temporal:
        return "reference"
    # A decoder patched by wan_spatial_shard (a pipeline that installs it itself) is no longer the module tree
    # WinoVae shares its parameters with.
    if getattr(vae, "_vllm_omni_wan_spatial_shard_installed", False):
        return "reference"
    split_dim = _shard_split_dim(vae)
    if split_dim is None and _shard_mode_unservable(vae):
        return "reference"
    if split_dim is not None:
        sharding = _sharding(vae, state, split_dim)
        supported = sharding.decode_supported(x) if component == "decoder" else sharding.encode_supported(x)
        return "sharded" if supported else "reference"
    if _tile_parallel(vae) or _tiled(vae, x, component):
        return "reference"
    return "wino"


def _sharding(vae: AutoencoderKLWan, state: _WinoState, split_dim: str):
    if state.sharding is None or state.sharding.split_dim != split_dim:
        from .sharding import WinoVaeSharding

        if state.sharding is not None:
            state.sharding.release()
        state.sharding = WinoVaeSharding(state.model, vae.distributed_executor.group, split_dim)
    return state.sharding


def _install_decoder(vae: AutoencoderKLWan, state: _WinoState) -> None:
    reference = vae._decode

    def _decode(z: torch.Tensor, return_dict: bool = True):
        route = _route(vae, state, z, "decoder")
        if route == "reference":
            if state.sharding is not None:
                state.sharding.release()
            return reference(z, return_dict=return_dict)
        # The kernels pick their own precisions (fp32 accumulation, fp16 Winograd data); autocast must not recast.
        with torch.autocast(device_type="cuda", enabled=False):
            if route == "sharded":
                out = state.sharding.decode(z)
                if dist.get_rank(group=state.sharding.group) != 0:
                    out = z.new_zeros(0)
            else:
                if state.sharding is not None:
                    state.sharding.release()
                out = state.model.decode(z, return_dict=False)[0]
        return DecoderOutput(sample=out) if return_dict else (out,)

    vae._decode = _decode


def _install_encoder(vae: AutoencoderKLWan, state: _WinoState) -> None:
    reference = vae._encode

    def _encode(x: torch.Tensor):
        route = _route(vae, state, x, "encoder")
        if route == "reference":
            if state.sharding is not None:
                state.sharding.release()
            return reference(x)
        with torch.autocast(device_type="cuda", enabled=False):
            if route == "sharded":
                return state.sharding.encode(x)
            if state.sharding is not None:
                state.sharding.release()
            return state.model._encode(x)

    vae._encode = _encode


def install_wino_vae(vae: nn.Module, component: str) -> WinoVaeReport:
    """Route ``component`` (``"decoder"`` / ``"encoder"``) of a loaded ``AutoencoderKLWan`` through WinoVae.

    Idempotent per component; both components share one WinoVae. Not installed (with the reason) for a VAE
    that is not a bf16 CUDA ``AutoencoderKLWan``, lacks the component, or whose structure WinoVae does not
    mirror.
    """
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
    state: _WinoState | None = vae.__dict__.get(_ATTR)
    if state is not None and component in state.components:
        return WinoVaeReport(component, installed=True)
    reason = _unsupported_reason(vae)
    if reason is None and getattr(vae, component, None) is None:
        reason = f"the VAE has no {component}"
    if reason is None and state is None:
        try:
            state = _WinoState(model=_build(vae))
        except ValueError as exc:
            reason = str(exc)
    if reason is not None:
        logger.warning("WinoVae %s not installed; the %s keeps its reference path: %s", component, component, reason)
        return WinoVaeReport(component, installed=False, reason=reason)
    assert state is not None
    vae.__dict__[_ATTR] = state
    _to_channels_last(vae, component, state)
    (_install_decoder if component == "decoder" else _install_encoder)(vae, state)
    state.components.add(component)
    return WinoVaeReport(component, installed=True)


def is_wino_installed(vae: nn.Module, component: str) -> bool:
    state: _WinoState | None = vae.__dict__.get(_ATTR)
    return state is not None and component in state.components


def uninstall_wino_vae(vae: nn.Module) -> None:
    """Return both components to the VAE's own paths and their conv weights to the layout they had."""
    state: _WinoState | None = vae.__dict__.pop(_ATTR, None)
    if state is None:
        return
    if state.sharding is not None:
        state.sharding.release()
    vae.__dict__.pop("_decode", None)
    vae.__dict__.pop("_encode", None)
    for conv in state.relaid:
        conv.to(memory_format=torch.contiguous_format)


class WinoVaeFastPath:
    """``vae_fast_path: wino`` / ``vae_encode_fast_path: wino`` on a diffusers ``AutoencoderKLWan`` (CUDA)."""

    name = "wino"
    levels: tuple[str, ...] = (WINO_LEVEL,)

    def matches(self, vae: nn.Module) -> bool:
        return isinstance(vae, AutoencoderKLWan)

    def supported(self, ctx: VaeFastPathContext) -> bool:
        platform = ctx.platform
        return platform is not None and bool(platform.is_cuda())

    def install(self, vae: nn.Module, component: str, level: str, ctx: VaeFastPathContext) -> WinoVaeReport:
        if level != WINO_LEVEL:
            raise ValueError(f"the wino fast path has only the {WINO_LEVEL!r} level, got {level!r}")
        return install_wino_vae(vae, component)


WINO_VAE_FAST_PATH = WinoVaeFastPath()

__all__ = [
    "WINO_LEVEL",
    "WINO_VAE_FAST_PATH",
    "WinoVaeFastPath",
    "WinoVaeReport",
    "install_wino_vae",
    "is_wino_installed",
    "uninstall_wino_vae",
]

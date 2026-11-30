# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The ``wino`` VAE fast path: :class:`~.wino_vae.WinoVae` behind a loaded diffusers ``AutoencoderKLWan``.

``install_wino_vae`` builds a :class:`WinoVae` with the VAE's config that holds the VAE's own parameters (the
same ``nn.Parameter`` objects, no copy), so weight updates, device moves and offloading of the diffusers modules
reach it. The installed component's convolution weights are converted to channels-last in place, once (WinoVae's
layout; keeping the reference layout would cost either a second copy of the weights or a re-layout per call).

The diffusers VAE keeps its modules and its public API. Its ``_decode`` / ``_encode`` take the VAE's own path by
default (on the channels-last weights, so within tolerance of the reference rather than bit-identical). WinoVae
serves a call only when all of these hold:

* inference: no autograd, no ``torch.compile`` tracing;
* a 5-D bf16 CUDA input; for encode, ``1 + k * scale_factor_temporal`` frames;
* without a distributed VAE: no spatial tiling the call would use (``use_tiling`` and a frame above the tile
  size, a memory setting WinoVae does not implement) and no tile-parallel execution (``vae_parallel_mode:
  tile``);
* under ``vae_parallel_mode: spatial_shard_height`` / ``spatial_shard_width``: a VAE group the size the mode
  was configured for, and a split axis that gives every rank at least one latent line (decode) or one unit of
  the spatial compression (encode, whose split axis must also be a multiple of it). WinoVae is then sharded over
  the group (:mod:`.sharding`), one sample at a time. Decode keeps the repo's spatial-shard contract (rank 0 of
  the group receives the video, the other ranks an empty placeholder); encode returns the latents on every rank.

Streamed chunk decode (``decode_with_chunks``) calls the decoder modules directly, not ``_decode``, and keeps the
reference path. A spatial-shard encode WinoVae declines runs the VAE's own encode, and a spatial-shard decode it
declines the VAE's own ``_decode``. That one runs the reference spatial-shard decode when the group can shard the
call (a latent narrower than the group, say), and the reference spatial-shard decode replaces the decoder's
convolutions with copies: once that has happened (by this call or a streamed chunk decode), WinoVae drops its
decoder at its next decode and the decoder stays on the reference path. When the group cannot shard (it is not
the size the mode was configured for), the VAE's own ``_decode`` takes tile-parallel or plain decode without
replacing anything, and WinoVae keeps its decoder.

A stage that holds one half of the VAE (``retain_stage_components``) gets WinoVae for that half.

WinoVae needs bf16 weights and inputs on CUDA. It is not bit-identical to the reference: the Winograd transforms
and the fused normalizations round differently.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from diffusers.models.autoencoders import AutoencoderKLWan
from diffusers.models.autoencoders.vae import DecoderOutput
from vllm.logger import init_logger

from vllm_omni.diffusion.vae_fast_path import VaeFastPathContext, check_encode_chunk_frames

logger = init_logger(__name__)

WINO_LEVEL = "wino"
COMPONENTS: tuple[str, ...] = ("decoder", "encoder")
_ATTR = "_vllm_omni_wino_vae"
# The diffusers modules each component's WinoVae path reads the weights of.
_COMPONENT_MODULES = {"decoder": ("decoder", "post_quant_conv"), "encoder": ("encoder", "quant_conv")}
# Set on the VAE by wan_spatial_shard once it has replaced the decoder's convolutions.
_SPATIAL_SHARD_PATCHED = "_vllm_omni_wan_spatial_shard_installed"


@dataclass(frozen=True)
class WinoVaeReport:
    """What :func:`install_wino_vae` did for one component of one VAE."""

    component: str
    installed: bool
    reason: str | None = None


@dataclass
class _WinoState:
    model: Any
    # Per component, the convs the install converted to channels-last (uninstall_wino_vae converts them to
    # contiguous_format, the layout they had when loaded; any other prior striding is not recorded).
    relaid: dict[str, list[nn.Module]] = field(default_factory=dict)
    # The sharded model under spatial_shard_*, built on first use (a collective over the VAE group).
    sharding: Any = None
    # Per installed component (the keys are what is installed), the instance attribute WinoVae set (``_decode`` /
    # ``_encode``): (its wrapper, whether the instance had that attribute before, the value it had). Uninstall puts
    # back exactly that, and only while the wrapper is still WinoVae's.
    wrappers: dict[str, tuple[Callable, bool, Any]] = field(default_factory=dict)


_WRAPPED = {"decoder": "_decode", "encoder": "_encode"}


def _wrap(vae: nn.Module, state: _WinoState, component: str, wrapper: Callable) -> None:
    attr = _WRAPPED[component]
    state.wrappers[component] = (wrapper, attr in vae.__dict__, vae.__dict__.get(attr))
    setattr(vae, attr, wrapper)


def _unwrap(vae: nn.Module, state: _WinoState, component: str) -> None:
    """Undo :func:`_wrap`: the instance attribute it replaced comes back (a compiled ``_encode``, say), or none when
    there was none. Left alone when something else has replaced WinoVae's wrapper since."""
    owned = state.wrappers.pop(component, None)
    attr = _WRAPPED[component]
    if owned is None or vae.__dict__.get(attr) is not owned[0]:
        return
    _, had, previous = owned
    if had:
        vae.__dict__[attr] = previous
    else:
        del vae.__dict__[attr]


def _component_modules(vae: nn.Module, component: str) -> list[tuple[str, nn.Module]]:
    """Every module of ``component``'s half of ``vae`` with its qualified name."""
    out: list[tuple[str, nn.Module]] = []
    for root in _COMPONENT_MODULES[component]:
        module = getattr(vae, root, None)
        if module is not None:
            out.extend(module.named_modules(prefix=root))
    return out


def _component_parameters(vae: nn.Module, component: str) -> list[tuple[str, nn.Parameter]]:
    return [
        (f"{name}.{attr}", p)
        for name, module in _component_modules(vae, component)
        for attr, p in module._parameters.items()
        if p is not None
    ]


def _own_forward(module: nn.Module) -> bool:
    """Whether calling ``module`` runs its diffusers / torch class's forward, which WinoVae's mirror reproduces: no
    instance ``forward`` other than an alias of that method or the attention alignment (same values, other strides), and
    no subclass that overrides it."""
    forward = type(module).forward
    if not getattr(forward, "__module__", "").startswith(("diffusers.", "torch.")):
        return False
    bound = module.__dict__.get("forward")
    if bound is None:
        return True
    func = getattr(bound, "__func__", None)
    if getattr(bound, "__self__", None) is not module:
        return False
    from vllm_omni.diffusion.distributed.autoencoders.wan_sdpa_alignment import aligned_wan_attention_forward

    return func is forward or func is aligned_wan_attention_forward


def _bypassed_reason(vae: nn.Module, component: str) -> str | None:
    """Why WinoVae cannot serve ``component`` as the VAE stands now, judged on what the mirror would skip: WinoVae binds
    the parameters and runs its own modules, so hooks and replaced forwards on the VAE's modules would never run, and
    the cached filters key on version counters inference tensors lack. Checked at install and before every call."""
    if nn.modules.module._global_forward_pre_hooks or nn.modules.module._global_forward_hooks:
        return "global module forward hooks are registered"
    for name, module in _component_modules(vae, component):
        if module._forward_pre_hooks or module._forward_hooks:
            return f"{name} has forward hooks"
        if not _own_forward(module):
            return f"{name} has a custom forward"
        for attr, p in module._parameters.items():
            if p is not None and p.is_inference():
                return f"{name}.{attr} is an inference tensor (its version counter keys WinoVae's derived filters)"
    return None


def _unsupported_reason(vae: nn.Module, component: str) -> str | None:
    if not isinstance(vae, AutoencoderKLWan):
        return f"{type(vae).__name__} is not an AutoencoderKLWan"
    # Judged on the half being installed: a pruned or differently placed other half does not decide it.
    params = _component_parameters(vae, component)
    if not params:
        return f"the {component} has no parameters"
    param = params[0][1]
    if param.dtype is not torch.bfloat16:
        return f"WinoVae runs in bf16; the {component} is {param.dtype}"
    if param.device.type != "cuda":
        return f"WinoVae runs on CUDA; the {component} is on {param.device.type}"
    # The kernels read every parameter of the component by address: one left in another dtype or on another device
    # would pass a first-parameter check and fail the first request.
    for name, p in params:
        if p.dtype is not torch.bfloat16 or p.device != param.device:
            return (
                f"{name} is {p.dtype} on {p.device}; WinoVae needs every {component} parameter in "
                f"torch.bfloat16 on {param.device}"
            )
    reason = _bypassed_reason(vae, component)
    if reason is not None:
        return reason
    from .wino_vae_kernels import kernels_available

    if not kernels_available():
        return "the CuTe DSL kernels (nvidia-cutlass-dsl, cuda-python) are unavailable"
    return _compile_probe(param.device.index if param.device.index is not None else 0)


@functools.cache
def _compile_probe(device: int) -> str | None:
    """Compile and run one kernel of each CuTe DSL family (the norm, the frame ops, the portable spatial Winograd) on
    a few KiB, so a DSL that imports but cannot build (too old, broken toolchain) refuses the install at load
    instead of failing a request. The load warm-up decodes a single frame, which never reaches most of them."""
    dev = torch.device("cuda", device)
    try:
        from .kernels.frame_ops import interleave_bias
        from .kernels.spatial_winograd import wino_spatial_in
        from .wino_vae_kernels import rms_norm_silu

        with torch.inference_mode():
            x = torch.zeros(1, 16, 2, 4, 4, dtype=torch.bfloat16, device=dev).to(memory_format=torch.channels_last_3d)
            rms_norm_silu(x, torch.ones(16, 1, 1, 1, dtype=torch.bfloat16, device=dev), None, 4.0)
            interleave_bias(torch.zeros(2, 16, 32, dtype=torch.bfloat16, device=dev), None)
            wino_spatial_in(torch.zeros(1, 4, 4, 16, dtype=torch.bfloat16, device=dev), 1, 0, 2, 2)
            torch.accelerator.synchronize(dev)
    except Exception as exc:  # noqa: BLE001 - any import, build or launch failure means the kernels cannot serve
        return f"the CuTe DSL kernels failed to compile: {type(exc).__name__}: {exc}"
    return None


def _present(vae: nn.Module, component: str) -> bool:
    return all(getattr(vae, root, None) is not None for root in _COMPONENT_MODULES[component])


def _drop(model: nn.Module, component: str) -> None:
    for root in _COMPONENT_MODULES[component]:
        setattr(model, root, None)


def _meta_model(vae: AutoencoderKLWan, encode_chunk_frames: int | None):
    from .wino_vae import WinoVae

    kwargs = {} if encode_chunk_frames is None else {"encode_chunk_frames": encode_chunk_frames}
    with torch.device("meta"):
        return WinoVae(dict(vae.config), **kwargs).eval()


def _bind(model: nn.Module, vae: AutoencoderKLWan, component: str) -> None:
    """Make ``component``'s half of ``model`` hold ``vae``'s parameter objects (it holds meta ones before)."""
    ours = dict(_component_parameters(model, component))
    theirs = dict(_component_parameters(vae, component))
    if ours.keys() != theirs.keys():
        missing = sorted(ours.keys() - theirs.keys())[:3]
        extra = sorted(theirs.keys() - ours.keys())[:3]
        raise ValueError(f"WinoVae and {type(vae).__name__} parameters differ: missing {missing}, extra {extra}")
    for name, param in theirs.items():
        own = ours[name]
        if own.shape != param.shape:
            raise ValueError(f"{name}: WinoVae has shape {tuple(own.shape)}, not {tuple(param.shape)}")
    for name, param in theirs.items():
        module_name, _, attr = name.rpartition(".")
        model.get_submodule(module_name)._parameters[attr] = param


def _build(vae: AutoencoderKLWan, component: str, encode_chunk_frames: int | None = None):
    """A WinoVae with ``vae``'s config holding only ``component``'s half, on ``vae``'s parameter objects. The other
    half is added by its own install (:func:`_add_half`): an uninstalled half must not keep the VAE's parameters
    alive after the VAE replaces them."""
    model = _meta_model(vae, encode_chunk_frames)
    for other in COMPONENTS:
        if other != component:
            _drop(model, other)
    stray = [name for name, p in model.named_parameters() if p.is_meta and not name.startswith(_prefixes(component))]
    if stray:
        raise ValueError(f"WinoVae has parameters outside the {component} it mirrors: {stray[:3]}")
    _bind(model, vae, component)
    return model


def _prefixes(component: str) -> tuple[str, ...]:
    return tuple(f"{root}." for root in _COMPONENT_MODULES[component])


def _add_half(vae: AutoencoderKLWan, component: str, state: _WinoState, rollback: ExitStack) -> None:
    """Give the shared model ``component``'s half (fresh mirror modules on ``vae``'s parameters); ``rollback`` drops
    it again."""
    fresh = _meta_model(vae, None)
    _unshard(state)  # the next sharded call sets the shard on every module, the new ones included
    for root in _COMPONENT_MODULES[component]:
        setattr(state.model, root, getattr(fresh, root))
    rollback.callback(_drop, state.model, component)
    _bind(state.model, vae, component)
    state.model.drop_derived()


def _to_channels_last(vae: AutoencoderKLWan, component: str, state: _WinoState, rollback: ExitStack) -> None:
    """Channels-last conv weights for ``component`` (WinoVae's layout), converted in place. ``rollback`` gets what
    puts the original tensors back without allocating (a conversion can run out of memory part way)."""
    relaid = state.relaid.setdefault(component, [])
    rollback.callback(state.relaid.pop, component, None)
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
                for param in conv.parameters(recurse=False):
                    rollback.callback(setattr, param, "data", param.data)
                conv.to(memory_format=fmt)  # type: ignore[call-overload]
                relaid.append(conv)


def _spatial_shard_mode(vae: AutoencoderKLWan) -> bool:
    """``vae_parallel_mode: spatial_shard_*`` on a ``DistributedAutoencoderKLWan``."""
    split_dim = getattr(vae, "_spatial_shard_decode_split_dim", None)
    return getattr(vae, "distributed_executor", None) is not None and split_dim is not None and bool(split_dim())


def _distributed(vae: AutoencoderKLWan) -> bool:
    is_distributed = getattr(vae, "is_distributed_enabled", None)
    return is_distributed is not None and bool(is_distributed())


def _tile_parallel(vae: AutoencoderKLWan) -> bool:
    executor = getattr(vae, "distributed_executor", None)
    if executor is None or getattr(executor, "parallel_mode", "tile") != "tile":
        return False
    return _distributed(vae)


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
    reason = _bypassed_reason(vae, component)
    if reason is not None:
        logger.warning_once("WinoVae %s serves no call while %s; the reference path runs", component, reason)
    if _spatial_shard_mode(vae) and _distributed(vae):
        executor = vae.distributed_executor
        if int(executor.parallel_size) != dist.get_world_size(group=executor.group):
            # A group that cannot shard: the VAE's own path warns and falls back to tile-parallel execution.
            return "reference"
        # Hooks are this process's own state, and both routes run collectives: the group takes one route.
        from .wino_vae_shard import all_ranks_agree

        if not all_ranks_agree(reason is None, executor.group):
            return "reference"
        sharding = _sharding(vae, state, vae._spatial_shard_decode_split_dim())
        supported = sharding.decode_supported(x) if component == "decoder" else sharding.encode_supported(x)
        return "sharded" if supported else "reference"
    if reason is not None or _tile_parallel(vae) or _tiled(vae, x, component):
        return "reference"
    return "wino"


def _sharding(vae: AutoencoderKLWan, state: _WinoState, split_dim: str):
    if state.sharding is None or state.sharding.split_dim != split_dim:
        from .sharding import WinoVaeSharding

        if state.sharding is not None:
            state.sharding.release()
        state.sharding = WinoVaeSharding(state.model, vae.distributed_executor.group, split_dim)
    return state.sharding


def _unshard(state: _WinoState) -> None:
    if state.sharding is not None:
        state.sharding.release()


def _drop_patched_decoder(vae: AutoencoderKLWan, state: _WinoState) -> None:
    """wan_spatial_shard replaced the decoder's convolutions with copies: WinoVae no longer shares the decoder's
    weights. Drop WinoVae's decoder (and its references to the replaced weights) and leave the decoder on the
    reference path."""
    logger.warning(
        "The Wan VAE decoder was patched for the reference spatial-shard decode (a call the sharded WinoVae does "
        "not serve); the decoder keeps the reference path from now on"
    )
    state.relaid.pop("decoder", None)
    _unwrap(vae, state, "decoder")
    _unshard(state)
    state.model.release_frame_buffers("decoder", direct=True)
    _drop(state.model, "decoder")
    if not state.wrappers:
        uninstall_wino_vae(vae)


def _per_sample(fn: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """``fn`` over a batch one sample at a time, into one preallocated result. WinoVae's fused kernels take one
    sample (a batch runs its eager paths); each call starts from fresh causal caches."""
    if x.shape[0] == 1:
        return fn(x)
    first = fn(x[:1])
    layout = torch.channels_last_3d if first.dim() == 5 else torch.contiguous_format
    out = torch.empty((x.shape[0], *first.shape[1:]), dtype=first.dtype, device=first.device, memory_format=layout)
    out[:1].copy_(first)
    del first
    for i in range(1, x.shape[0]):
        out[i : i + 1].copy_(fn(x[i : i + 1]))
    return out


def _install_decoder(vae: AutoencoderKLWan, state: _WinoState) -> None:
    reference = vae._decode

    def _decode(z: torch.Tensor, return_dict: bool = True):
        if getattr(vae, _SPATIAL_SHARD_PATCHED, False):
            _drop_patched_decoder(vae, state)
            return reference(z, return_dict=return_dict)
        route = _route(vae, state, z, "decoder")
        if route == "reference":
            _unshard(state)
            out = reference(z, return_dict=return_dict)
            if getattr(vae, _SPATIAL_SHARD_PATCHED, False):
                _drop_patched_decoder(vae, state)
            return out
        # The kernels pick their own precisions (fp32 accumulation, fp16 Winograd data); autocast must not recast.
        with torch.autocast(device_type="cuda", enabled=False):
            if route == "sharded":
                out = state.sharding.decode(z, dst=0)
            else:
                _unshard(state)
                out = _per_sample(lambda sample: state.model.decode(sample, return_dict=False)[0], z)
        return DecoderOutput(sample=out) if return_dict else (out,)

    _wrap(vae, state, "decoder", _decode)


def _install_encoder(vae: AutoencoderKLWan, state: _WinoState) -> None:
    reference = vae._encode

    def _encode(x: torch.Tensor):
        route = _route(vae, state, x, "encoder")
        if route == "reference":
            _unshard(state)
            return reference(x)
        with torch.autocast(device_type="cuda", enabled=False):
            if route == "sharded":
                return state.sharding.encode(x)
            _unshard(state)
            return _per_sample(state.model._encode, x)

    _wrap(vae, state, "encoder", _encode)


def _set_encode_chunk_frames(state: _WinoState, frames: int | None) -> None:
    """A successful install's explicit chunk size applies to the model both components share; None keeps it. A
    refused install changes nothing."""
    if frames is not None:
        state.model.encode_chunk_frames = frames


def install_wino_vae(vae: nn.Module, component: str, *, encode_chunk_frames: int | None = None) -> WinoVaeReport:
    """Route ``component`` (``"decoder"`` / ``"encoder"``) of a loaded ``AutoencoderKLWan`` through WinoVae.

    Idempotent per component; both components share one WinoVae, built by the first install. ``encode_chunk_frames``:
    pixel frames per encoder pass (a positive multiple of 4, see ``wino_encode_chunk_frames``; anything else raises
    ``ValueError``). A value given to a successful install (an idempotent one included) applies to the shared model
    from then on; a refused install leaves it as it was, and None keeps the current one (the default on the first
    install). Not installed (with the reason) for a VAE that is not a bf16 CUDA
    ``AutoencoderKLWan``, lacks the component, has a parameter of the component in another dtype or on another
    device, or whose structure WinoVae does not mirror. Installing sets the instance's ``_decode`` / ``_encode``
    (WinoVae's wrapper) and converts the component's conv weights to channels-last in place; see
    :func:`uninstall_wino_vae` for what is put back.
    """
    if component not in COMPONENTS:
        raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
    state: _WinoState | None = vae.__dict__.get(_ATTR)
    if encode_chunk_frames is not None:
        check_encode_chunk_frames(encode_chunk_frames)
    if state is not None and component in state.wrappers:
        _set_encode_chunk_frames(state, encode_chunk_frames)
        return WinoVaeReport(component, installed=True)
    reason: str | None
    if not _present(vae, component):
        # A stage that pruned this half (retain_stage_components): nothing to serve.
        reason = f"the VAE has no {component}"
        logger.info("WinoVae %s not installed: %s", component, reason)
        return WinoVaeReport(component, installed=False, reason=reason)
    with ExitStack() as rollback:
        # Everything that can fail on this rank alone runs before the agreement below; what it changed is undone
        # unless the install commits.
        try:
            if getattr(vae, _SPATIAL_SHARD_PATCHED, False) and component == "decoder":
                reason = "the decoder was patched for the reference spatial-shard decode"
            else:
                reason = _unsupported_reason(vae, component)
            if reason is None and state is None:
                state = _WinoState(model=_build(vae, component, encode_chunk_frames))
            elif reason is None:
                assert state is not None
                _add_half(vae, component, state, rollback)
            if reason is None:
                assert state is not None
                _to_channels_last(vae, component, state, rollback)
        except Exception as exc:  # noqa: BLE001 - a rank that fails here must still reach the agreement below
            reason = str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"
        if _spatial_shard_mode(vae) and _distributed(vae):
            # Installed or not decides which collectives this rank runs at decode time (WinoVae's halo exchange or
            # the reference spatial-shard decode's): the VAE group installs on every rank or on none.
            from .wino_vae_shard import all_ranks_agree

            if not all_ranks_agree(reason is None, vae.distributed_executor.group) and reason is None:
                reason = "another rank of the VAE group cannot run WinoVae"
        if reason is not None:
            logger.warning(
                "WinoVae %s not installed; the %s keeps its reference path: %s", component, component, reason
            )
            return WinoVaeReport(component, installed=False, reason=reason)
        assert state is not None
        # Commit: attribute stores only, nothing here can fail part way.
        _set_encode_chunk_frames(state, encode_chunk_frames)
        vae.__dict__[_ATTR] = state
        (_install_decoder if component == "decoder" else _install_encoder)(vae, state)
        rollback.pop_all()
    return WinoVaeReport(component, installed=True)


def is_wino_installed(vae: nn.Module, component: str) -> bool:
    state: _WinoState | None = vae.__dict__.get(_ATTR)
    return state is not None and component in state.wrappers


def release_wino_vae_caches(vae: nn.Module) -> None:
    """Free WinoVae's device memory that lives outside the VAE's parameters: the tensors derived from the weights,
    the frame buffers, the symmetric-memory halo buffers and the cuDNN graph workspaces. The next call rebuilds them
    from the weights as they are then. Called on every rank of the VAE group (worker sleep, weight updates)."""
    state: _WinoState | None = vae.__dict__.get(_ATTR)
    if state is None:
        return
    # First what cannot fail: after a weight update no stale filter may serve the next call, even when freeing a
    # buffer below raises (an event record or a synchronize can).
    state.model.drop_derived()
    if state.sharding is not None:
        state.sharding.free_buffers()
    state.model.release_frame_buffers(direct=True)
    from .cudnn_conv import clear_plans

    clear_plans()


def uninstall_wino_vae(vae: nn.Module) -> None:
    """Return the installed components to the VAE's own paths.

    For each, the instance ``_decode`` / ``_encode`` WinoVae set goes back to what the instance had before the
    install (the attribute is removed when it had none), provided WinoVae's wrapper is still there; a wrapper set
    over it later is left in place. Conv weights the install converted to channels-last become
    ``contiguous_format``, the layout of a loaded diffusers VAE; a different prior striding is not restored."""
    state: _WinoState | None = vae.__dict__.pop(_ATTR, None)
    if state is None:
        return
    _unshard(state)
    for component in list(state.wrappers):
        _unwrap(vae, state, component)
    for convs in state.relaid.values():
        for conv in convs:
            conv.to(memory_format=torch.contiguous_format)  # type: ignore[call-overload]
    state.model.release_frame_buffers(direct=True)
    from .cudnn_conv import clear_plans

    clear_plans()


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
        return install_wino_vae(vae, component, encode_chunk_frames=ctx.wino_encode_chunk_frames)

    def release_caches(self, vae: nn.Module) -> None:
        release_wino_vae_caches(vae)


WINO_VAE_FAST_PATH = WinoVaeFastPath()

__all__ = [
    "WINO_LEVEL",
    "WINO_VAE_FAST_PATH",
    "WinoVaeFastPath",
    "WinoVaeReport",
    "install_wino_vae",
    "is_wino_installed",
    "release_wino_vae_caches",
    "uninstall_wino_vae",
]

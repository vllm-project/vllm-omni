# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pluggable VAE fast paths, selected by ``vae_fast_path`` / ``vae_encode_fast_path``.

A fast path is a :class:`VaeFastPath` registered with :func:`register_vae_fast_path`. At model load,
:func:`apply_vae_fast_paths` finds the pipeline's VAEs and, for the decoder and the encoder of each one, installs
the most recently registered fast path that matches the VAE and serves the configured level.

The shared levels are a contract every fast path that serves them keeps:

* ``off``: the reference forwards.
* ``lossless`` (default): bit-identical to the reference forwards.
* ``channels_last``: may change values within the tolerance the fast path documents.

A fast path may instead own levels of its own (``VaeFastPath.levels``), such as ``wino``; only it serves them.
A fast path that cannot honour a level for a VAE reports it as not installed rather than approximating it.
An exception from a fast path's ``install`` is logged and does not abort model loading: that component keeps its
reference forwards.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)

COMPONENTS: tuple[str, ...] = ("decoder", "encoder")


def vae_compile_allowed(enforce_eager: bool, platform: Any) -> bool:
    """Whether a VAE fast path may use ``torch.compile``.

    Same precedence as the DiT compile decision in ``diffusion_model_runner.py``: ``--enforce-eager`` vetoes
    compilation, then the platform must support torch inductor. A platform that cannot answer (the base
    ``OmniPlatform`` raises ``NotImplementedError``) gets no compile.
    """
    if enforce_eager or platform is None:
        return False
    try:
        return bool(platform.supports_torch_inductor())
    except NotImplementedError:
        return False


@dataclass(frozen=True)
class VaeFastPathContext:
    """What a fast path may base its decisions on, taken from the stage config at load time."""

    decode_level: str = "lossless"
    encode_level: str = "lossless"
    platform: Any = None
    enforce_eager: bool = False
    # Pixel frames per WinoVae encoder pass (``wino`` level only); None: WinoVae's default.
    wino_encode_chunk_frames: int | None = None

    @classmethod
    def from_config(cls, od_config: Any, platform: Any) -> VaeFastPathContext:
        return cls(
            decode_level=getattr(od_config, "vae_fast_path", "lossless"),
            encode_level=getattr(od_config, "vae_encode_fast_path", "lossless"),
            platform=platform,
            enforce_eager=bool(getattr(od_config, "enforce_eager", False)),
            wino_encode_chunk_frames=getattr(od_config, "wino_encode_chunk_frames", None),
        )

    def level(self, component: str) -> str:
        if component not in COMPONENTS:
            raise ValueError(f"component must be one of {COMPONENTS}, got {component!r}")
        return self.decode_level if component == "decoder" else self.encode_level

    def compile_allowed(self) -> bool:
        return vae_compile_allowed(self.enforce_eager, self.platform)


def check_encode_chunk_frames(frames: object, name: str = "encode_chunk_frames") -> int:
    """``frames`` as a pixel-frames-per-encoder-pass setting (``wino_encode_chunk_frames``): a positive multiple of
    4, so every pass ends at the same temporal-downsampler parity. The one rule for the config and direct callers."""
    if type(frames) is not int or frames < 4 or frames % 4:
        raise ValueError(f"{name} must be a positive multiple of 4, got {frames!r}")
    return frames


class VaeFastPathResult(Protocol):
    installed: bool
    reason: str | None


# The levels a fast path serves unless it declares its own ``levels``.
SHARED_LEVELS: tuple[str, ...] = ("lossless", "channels_last")


class VaeFastPath(Protocol):
    """One family of VAE fast paths (for example every Wan-style causal VAE).

    An optional ``levels`` attribute names the levels it serves (default :data:`SHARED_LEVELS`).
    """

    name: str

    def matches(self, vae: nn.Module) -> bool:
        """Whether this fast path is the one responsible for ``vae``."""
        ...

    def supported(self, ctx: VaeFastPathContext) -> bool:
        """Whether it can run in ``ctx`` at all (platform, ...). Unsupported VAEs keep the reference forwards."""
        ...

    def install(self, vae: nn.Module, component: str, level: str, ctx: VaeFastPathContext) -> VaeFastPathResult:
        """Install ``component`` (``"decoder"`` / ``"encoder"``) at ``level`` (never ``"off"``). Idempotent."""
        ...

    # Optional: ``release_caches(vae)`` frees device memory the fast path allocated outside the VAE's parameters and
    # buffers (tensors derived from the weights, workspaces), to be rebuilt on the next call; a no-op for a VAE it
    # did not install on. See :func:`release_vae_fast_path_caches`.


# Built-ins are imported on first use so that importing this module pulls in no model code.
_BUILTIN_FAST_PATHS: tuple[str, ...] = (
    "vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath.entry:WAN_FAMILY_FAST_PATH",
    "vllm_omni.diffusion.distributed.autoencoders.wino_vae.entry:WINO_VAE_FAST_PATH",
)
_FAST_PATHS: list[VaeFastPath] = []
_BUILTINS_LOADED = False


def _load_builtins() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    builtins: list[VaeFastPath] = []
    for spec in _BUILTIN_FAST_PATHS:
        module_name, attr = spec.split(":")
        try:
            builtins.append(getattr(importlib.import_module(module_name), attr))
        except (ImportError, AttributeError) as exc:
            logger.debug("VAE fast path %s unavailable: %s", spec, exc)
    # Registered before first use: keep the user's entry, which is newer and wins.
    registered = {fp.name for fp in _FAST_PATHS}
    _FAST_PATHS[:0] = [fp for fp in builtins if fp.name not in registered]


def register_vae_fast_path(fast_path: VaeFastPath) -> None:
    """Make ``fast_path`` eligible. Re-registering a name replaces it; the latest registration wins a VAE."""
    _load_builtins()
    _FAST_PATHS[:] = [fp for fp in _FAST_PATHS if fp.name != fast_path.name] + [fast_path]


def unregister_vae_fast_path(name: str) -> None:
    _load_builtins()
    _FAST_PATHS[:] = [fp for fp in _FAST_PATHS if fp.name != name]


def vae_fast_paths() -> tuple[VaeFastPath, ...]:
    _load_builtins()
    return tuple(_FAST_PATHS)


def fast_path_levels(fast_path: VaeFastPath) -> tuple[str, ...]:
    return tuple(getattr(fast_path, "levels", SHARED_LEVELS))


def find_vae_fast_path(vae: nn.Module, level: str = "lossless") -> VaeFastPath | None:
    """The fast path that serves ``vae`` at ``level``."""
    for fast_path in reversed(vae_fast_paths()):
        if level in fast_path_levels(fast_path) and fast_path.matches(vae):
            return fast_path
    return None


def _pipeline_vaes(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery

    candidates: list[tuple[str, nn.Module]] = []
    try:
        discovered = ModuleDiscovery.discover(model)
        candidates = list(zip(discovered.vae_names, discovered.vaes, strict=True))
    except Exception:
        logger.debug("VAE fast path: component discovery failed; falling back to `vae`", exc_info=True)
    if not candidates and isinstance(getattr(model, "vae", None), nn.Module):
        candidates = [("vae", model.vae)]
    yield from candidates


def _warn_unserved_owned_levels(ctx: VaeFastPathContext, usable: list[VaeFastPath]) -> set[str]:
    """A level only one fast path serves is an explicit request for it: say so when this platform cannot run it.
    Returns the components warned about."""
    warned = set()
    for component in COMPONENTS:
        level = ctx.level(component)
        if level == "off" or level in SHARED_LEVELS or any(level in fast_path_levels(fp) for fp in usable):
            continue
        owners = [fp.name for fp in vae_fast_paths() if level in fast_path_levels(fp)]
        logger.warning(
            "VAE %s fast path level %r (%s) is not supported on this platform; the %s keeps its reference path",
            component,
            level,
            ", ".join(owners) or "no registered fast path",
            component,
        )
        warned.add(component)
    return warned


def apply_vae_fast_paths(model: nn.Module, od_config: Any, *, platform: Any) -> None:
    """Install the registered fast paths on every VAE of ``model``; see the module docstring."""
    ctx = VaeFastPathContext.from_config(od_config, platform)
    if ctx.decode_level == "off" and ctx.encode_level == "off":
        return
    # Platform support first: matching a VAE may load a fast path's families, which unsupported platforms skip.
    usable = [fast_path for fast_path in reversed(vae_fast_paths()) if fast_path.supported(ctx)]
    warned = _warn_unserved_owned_levels(ctx, usable)
    if not usable:
        logger.debug("No VAE fast path is supported on this platform")
        return
    for name, vae in _pipeline_vaes(model):
        # Each matcher is asked at most once per VAE, and only while no later registration serving the level has
        # claimed the VAE: a matcher may import model families or fail, so unrelated ones are left alone.
        matched: dict[int, bool] = {}

        def _matches(fast_path: VaeFastPath, vae: nn.Module = vae) -> bool:
            if id(fast_path) not in matched:
                matched[id(fast_path)] = bool(fast_path.matches(vae))
            return matched[id(fast_path)]

        for component in COMPONENTS:
            level = ctx.level(component)
            if level == "off":
                continue
            fast_path = next((fp for fp in usable if level in fast_path_levels(fp) and _matches(fp)), None)
            if fast_path is None:
                if level not in SHARED_LEVELS and component not in warned:
                    logger.warning(
                        "No VAE %s fast path serves level %r on %s (%s); the %s keeps its reference path",
                        component,
                        level,
                        name,
                        type(vae).__name__,
                        component,
                    )
                else:
                    logger.debug("No VAE %s fast path serves level %r on %s", component, level, name)
                continue
            try:
                report = fast_path.install(vae, component, level, ctx)
            except Exception:
                logger.warning(
                    "Failed to install the %s VAE %s fast path on %s; using the reference %s",
                    fast_path.name,
                    component,
                    name,
                    component,
                    exc_info=True,
                )
                continue
            if report.installed:
                logger.info("VAE %s fast path %s (%s) active on %s", component, fast_path.name, level, name)


def release_vae_fast_path_caches(model: nn.Module | None) -> None:
    """Have every fast path free the device memory it holds outside ``model``'s parameters and buffers.

    The worker calls this before it sleeps (the sleep frees only the allocator pools the weights live in) and after a
    weight update (in-place copies do not mark derived tensors stale). Fast paths rebuild what they need on the next
    call. Failures are logged, never raised. Called on every rank: a fast path may free collective allocations."""
    if model is None or not _BUILTINS_LOADED:
        return  # no fast path was ever consulted in this process
    releasers = [(fp.name, getattr(fp, "release_caches", None)) for fp in vae_fast_paths()]
    releasers = [(fast_path_name, release) for fast_path_name, release in releasers if callable(release)]
    if not releasers:
        return
    for name, vae in _pipeline_vaes(model):
        for fast_path_name, release in releasers:
            try:
                release(vae)
            except Exception:
                logger.warning(
                    "VAE fast path %s failed to release its caches on %s", fast_path_name, name, exc_info=True
                )


__all__ = [
    "COMPONENTS",
    "SHARED_LEVELS",
    "VaeFastPath",
    "VaeFastPathContext",
    "VaeFastPathResult",
    "apply_vae_fast_paths",
    "check_encode_chunk_frames",
    "fast_path_levels",
    "find_vae_fast_path",
    "register_vae_fast_path",
    "release_vae_fast_path_caches",
    "unregister_vae_fast_path",
    "vae_compile_allowed",
    "vae_fast_paths",
]

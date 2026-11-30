# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the pluggable VAE fast-path layer (``vllm_omni.diffusion.vae_fast_path``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MethodType, SimpleNamespace

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLWan
from torch import nn

from tests.diffusion.distributed.test_wan_vae_encoder_fastpath import CONFIG
from vllm_omni.diffusion import vae_fast_path as vfp
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as fastpath_forwards
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    install_wan_vae_encoder_fastpath,
    is_encoder_installed,
    reference_forward_copy,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath.entry import WAN_FAMILY_FAST_PATH

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _ToyVae(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.decoder = nn.Linear(2, 2)


@dataclass(frozen=True)
class _Report:
    installed: bool = True
    reason: str | None = None


@dataclass(eq=False)
class _ToyFastPath:
    name: str = "toy"
    platform_ok: bool = True
    fail: str | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)

    def matches(self, vae: nn.Module) -> bool:
        return isinstance(vae, _ToyVae)

    def supported(self, ctx: vfp.VaeFastPathContext) -> bool:
        return self.platform_ok

    def install(self, vae, component, level, ctx):
        if component == self.fail:
            raise RuntimeError("injected failure")
        self.calls.append((component, level))
        return _Report()


@pytest.fixture
def toy_fast_path():
    fast_path = _ToyFastPath()
    vfp.register_vae_fast_path(fast_path)
    yield fast_path
    vfp.unregister_vae_fast_path(fast_path.name)


def _pipeline(vae: nn.Module) -> nn.Module:
    model = nn.Module()
    model.vae = vae
    return model


def test_wan_family_is_built_in() -> None:
    assert WAN_FAMILY_FAST_PATH in vfp.vae_fast_paths()
    assert vfp.find_vae_fast_path(AutoencoderKLWan(**CONFIG)) is WAN_FAMILY_FAST_PATH
    assert vfp.find_vae_fast_path(nn.Linear(2, 2)) is None


def test_registered_fast_path_gets_its_vae_and_both_levels(toy_fast_path) -> None:
    assert vfp.find_vae_fast_path(_ToyVae()) is toy_fast_path
    vfp.apply_vae_fast_paths(
        _pipeline(_ToyVae()),
        SimpleNamespace(vae_fast_path="channels_last", vae_encode_fast_path="lossless"),
        platform=None,
    )
    assert toy_fast_path.calls == [("decoder", "channels_last"), ("encoder", "lossless")]


@pytest.mark.parametrize(
    ("decode", "encode", "expected"),
    [
        ("off", "lossless", [("encoder", "lossless")]),
        ("lossless", "off", [("decoder", "lossless")]),
        ("off", "off", []),
    ],
)
def test_off_components_are_not_installed(toy_fast_path, decode, encode, expected) -> None:
    vfp.apply_vae_fast_paths(
        _pipeline(_ToyVae()), SimpleNamespace(vae_fast_path=decode, vae_encode_fast_path=encode), platform=None
    )
    assert toy_fast_path.calls == expected


def test_unsupported_platform_and_failures_keep_the_reference(toy_fast_path) -> None:
    config = SimpleNamespace(vae_fast_path="lossless", vae_encode_fast_path="lossless")
    toy_fast_path.platform_ok = False
    matched = []
    toy_fast_path.matches = lambda vae: matched.append(vae) or True  # type: ignore[method-assign]
    vfp.apply_vae_fast_paths(_pipeline(_ToyVae()), config, platform=None)
    assert toy_fast_path.calls == []
    # Platform support is checked before matching, which may load a fast path's families (imports).
    assert matched == []
    del toy_fast_path.matches

    toy_fast_path.platform_ok = True
    toy_fast_path.fail = "decoder"
    vfp.apply_vae_fast_paths(_pipeline(_ToyVae()), config, platform=None)
    assert toy_fast_path.calls == [("encoder", "lossless")]


def test_latest_registration_wins_and_names_replace() -> None:
    first, second = _ToyFastPath(name="toy_a"), _ToyFastPath(name="toy_b")
    try:
        vfp.register_vae_fast_path(first)
        vfp.register_vae_fast_path(second)
        assert vfp.find_vae_fast_path(_ToyVae()) is second
        replacement = _ToyFastPath(name="toy_a")
        vfp.register_vae_fast_path(replacement)
        assert not any(fp is first for fp in vfp.vae_fast_paths())
        assert vfp.find_vae_fast_path(_ToyVae()) is replacement
    finally:
        vfp.unregister_vae_fast_path("toy_a")
        vfp.unregister_vae_fast_path("toy_b")
    assert vfp.find_vae_fast_path(_ToyVae()) is None


@dataclass(eq=False)
class _OwnLevelFastPath(_ToyFastPath):
    name: str = "toy_own"
    levels: tuple[str, ...] = ("own",)


@dataclass(frozen=True)
class _Levels:
    """The two fields ``apply_vae_fast_paths`` reads, for a synthetic level ``OmniDiffusionConfig`` rejects."""

    vae_fast_path: str
    vae_encode_fast_path: str


def _warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The module logger's warnings (vLLM loggers do not propagate to pytest's capture)."""
    seen: list[str] = []
    monkeypatch.setattr(vfp.logger, "warning", lambda msg, *args, **kwargs: seen.append(msg % args))
    return seen


def test_a_fast_path_with_its_own_level_serves_only_that_level(toy_fast_path) -> None:
    """An own-level fast path registered after the shared one does not take the VAE at the shared levels."""
    own = _OwnLevelFastPath()
    vfp.register_vae_fast_path(own)
    try:
        assert vfp.find_vae_fast_path(_ToyVae()) is toy_fast_path
        assert vfp.find_vae_fast_path(_ToyVae(), "own") is own
        vfp.apply_vae_fast_paths(
            _pipeline(_ToyVae()), _Levels(vae_fast_path="own", vae_encode_fast_path="lossless"), platform=None
        )
        assert own.calls == [("decoder", "own")]
        assert toy_fast_path.calls == [("encoder", "lossless")]
    finally:
        vfp.unregister_vae_fast_path(own.name)


@dataclass(eq=False)
class _SentinelFastPath(_ToyFastPath):
    """Fails the test if anyone asks it whether it matches."""

    name: str = "toy_sentinel"

    def matches(self, vae: nn.Module) -> bool:
        raise AssertionError("a lower-priority matcher was consulted after a winner")


@pytest.mark.parametrize("decode, encode", [("own", "off"), ("own", "own"), ("lossless", "lossless")])
def test_matching_stops_at_the_winner(decode: str, encode: str) -> None:
    """A matcher is consulted only while no later registration serving the level has claimed the VAE: a winner for
    every requested component leaves the earlier registrations alone (their matchers may import model families)."""
    sentinel, shared, own = _SentinelFastPath(), _ToyFastPath(name="toy_shared"), _OwnLevelFastPath()
    try:
        for fast_path in (sentinel, shared, own):
            vfp.register_vae_fast_path(fast_path)
        vfp.apply_vae_fast_paths(
            _pipeline(_ToyVae()), _Levels(vae_fast_path=decode, vae_encode_fast_path=encode), platform=None
        )
        expected = [(c, lvl) for c, lvl in (("decoder", decode), ("encoder", encode)) if lvl != "off"]
        assert own.calls + shared.calls == expected
        assert sentinel.calls == []
        assert vfp.find_vae_fast_path(_ToyVae(), decode) is (own if decode == "own" else shared)
    finally:
        for fast_path in (sentinel, shared, own):
            vfp.unregister_vae_fast_path(fast_path.name)


@dataclass(eq=False)
class _CachingFastPath(_ToyFastPath):
    name: str = "toy_caching"
    released: list[nn.Module] = field(default_factory=list)

    def release_caches(self, vae: nn.Module) -> None:
        self.released.append(vae)


def test_release_reaches_every_vae_and_survives_failures(monkeypatch) -> None:
    caching = _CachingFastPath()

    @dataclass(eq=False)
    class _Broken(_ToyFastPath):
        name: str = "toy_broken"

        def release_caches(self, vae: nn.Module) -> None:
            raise RuntimeError("injected failure")

    warnings = _warnings(monkeypatch)
    try:
        vfp.register_vae_fast_path(caching)
        vfp.register_vae_fast_path(_Broken())
        vae = _ToyVae()
        vfp.release_vae_fast_path_caches(_pipeline(vae))
        vfp.release_vae_fast_path_caches(None)
        assert caching.released == [vae]
        assert len(warnings) == 1 and "toy_broken" in warnings[0], warnings
    finally:
        vfp.unregister_vae_fast_path(caching.name)
        vfp.unregister_vae_fast_path("toy_broken")


def test_an_unsupported_own_level_warns_and_keeps_the_reference(toy_fast_path, monkeypatch) -> None:
    own = _OwnLevelFastPath(platform_ok=False)
    vfp.register_vae_fast_path(own)
    warnings = _warnings(monkeypatch)
    try:
        vfp.apply_vae_fast_paths(
            _pipeline(_ToyVae()), _Levels(vae_fast_path="own", vae_encode_fast_path="off"), platform=None
        )
        assert own.calls == [] and toy_fast_path.calls == []
        assert len(warnings) == 1 and "'own'" in warnings[0] and "toy_own" in warnings[0], warnings
    finally:
        vfp.unregister_vae_fast_path(own.name)


class _NamedPlatform:
    """A platform that is CUDA or not (XPU, ROCm, NPU, ... all answer ``is_cuda() == False``)."""

    def __init__(self, cuda: bool) -> None:
        self._cuda = cuda

    def is_cuda(self) -> bool:
        return self._cuda

    def is_xpu(self) -> bool:
        return not self._cuda


@pytest.mark.parametrize("level", ["lossless", "channels_last"])
@pytest.mark.parametrize("cuda", [True, False])
def test_wino_never_takes_the_shared_levels(level: str, cuda: bool) -> None:
    """The shared levels keep the Wan-family fast path on every platform; wino only answers its own level."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.entry import WINO_VAE_FAST_PATH

    vae = AutoencoderKLWan(**CONFIG)
    assert WINO_VAE_FAST_PATH in vfp.vae_fast_paths()
    assert vfp.find_vae_fast_path(vae, level) is WAN_FAMILY_FAST_PATH
    assert vfp.find_vae_fast_path(vae, "wino") is WINO_VAE_FAST_PATH
    assert WINO_VAE_FAST_PATH.supported(vfp.VaeFastPathContext(platform=_NamedPlatform(cuda))) is cuda


def test_wino_on_a_non_cuda_platform_keeps_the_reference(monkeypatch) -> None:
    """XPU / ROCm / NPU: wino is not supported, the VAE keeps its forwards and the user is told."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    vae = AutoencoderKLWan(**CONFIG)
    forwards = {name: m.forward for name, m in vae.named_modules()}
    warnings = _warnings(monkeypatch)
    vfp.apply_vae_fast_paths(
        _pipeline(vae),
        OmniDiffusionConfig(vae_fast_path="wino", vae_encode_fast_path="off"),
        platform=_NamedPlatform(cuda=False),
    )
    assert {name: m.forward for name, m in vae.named_modules()} == forwards
    assert "_decode" not in vae.__dict__
    assert len(warnings) == 1 and "'wino'" in warnings[0], warnings


def test_context_reads_the_stage_config() -> None:
    ctx = vfp.VaeFastPathContext.from_config(SimpleNamespace(vae_encode_fast_path="off", enforce_eager=True), "p")
    assert (ctx.level("decoder"), ctx.level("encoder"), ctx.platform, ctx.enforce_eager) == (
        "lossless",
        "off",
        "p",
        True,
    )
    with pytest.raises(ValueError, match="component"):
        ctx.level("vae")


class _Platform:
    def __init__(self, answer):
        self.answer = answer

    def supports_torch_inductor(self) -> bool:
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.mark.parametrize(
    ("enforce_eager", "platform", "expected"),
    [
        (False, _Platform(True), True),
        (True, _Platform(True), False),  # --enforce-eager vetoes before the platform is asked
        (False, _Platform(False), False),
        (False, _Platform(NotImplementedError()), False),
        (False, None, False),
    ],
)
def test_compile_allowed_precedence(enforce_eager, platform, expected) -> None:
    assert vfp.vae_compile_allowed(enforce_eager, platform) is expected
    assert vfp.VaeFastPathContext(platform=platform, enforce_eager=enforce_eager).compile_allowed() is expected


def _is_reference_forward(module: nn.Module) -> bool:
    forward = module.forward
    return isinstance(forward, MethodType) and forward.__func__ is type(module).forward


def test_reference_forward_copy_drops_bindings_and_shares_weights() -> None:
    torch.manual_seed(0)
    vae = AutoencoderKLWan(**CONFIG).eval()
    assert install_wan_vae_encoder_fastpath(vae, level="lossless").installed
    bound = [m for m in vae.encoder.modules() if fastpath_forwards.CFG_ATTR in m.__dict__]
    assert bound

    copied = reference_forward_copy(vae.encoder)

    assert all(_is_reference_forward(m) for m in copied.modules())
    assert not any(fastpath_forwards.CFG_ATTR in m.__dict__ for m in copied.modules())
    # The original keeps its installation and shares every tensor with the copy.
    assert is_encoder_installed(vae)
    assert all(fastpath_forwards.CFG_ATTR in m.__dict__ for m in bound)
    for (name, a), (_, b) in zip(vae.encoder.named_parameters(), copied.named_parameters(), strict=True):
        assert a is b, name
    assert copied.state_dict().keys() == vae.encoder.state_dict().keys()

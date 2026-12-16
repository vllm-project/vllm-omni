# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The ``wino`` VAE fast path: WinoVae behind a diffusers ``AutoencoderKLWan``, against the diffusers model.

Random weights on a small Cosmos3-shaped config (residual blocks, 2x2 patches, 12 pixel channels).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLWan

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion import vae_fast_path as vfp
from vllm_omni.diffusion.distributed.autoencoders.wino_vae import entry
from vllm_omni.diffusion.distributed.autoencoders.wino_vae.entry import (
    WINO_VAE_FAST_PATH,
    install_wino_vae,
    is_wino_installed,
    uninstall_wino_vae,
)

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    pytest.mark.nvidia_only,
    *hardware_marks(res={"cuda": ["L4", "H100", "B200"]}, num_cards=1),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None, reason="WinoVae runs on NVIDIA CUDA"
    ),
]

DEVICE = "cuda"
DTYPE = torch.bfloat16
CONFIG: dict[str, Any] = dict(
    base_dim=16,
    decoder_base_dim=24,
    z_dim=8,
    dim_mult=[1, 2, 2, 2],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    dropout=0.0,
    is_residual=True,
    in_channels=12,
    out_channels=12,
    patch_size=2,
    scale_factor_temporal=4,
    scale_factor_spatial=16,
    latents_mean=[0.0] * 8,
    latents_std=[1.0] * 8,
)
# WinoVae rounds differently from the reference (fewer roundings, fp32 reductions, Winograd transforms);
# random weights amplify those last-bit differences.
REL_L2 = 2e-2


@pytest.fixture(autouse=True)
def isolated_cudnn_plans(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """A private, empty cuDNN plan cache per test (each process searches its plans; the user's cache stays)."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import cudnn_conv

    def reset() -> None:
        cudnn_conv._plan_choices = None
        cudnn_conv._convs.clear()

    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    reset()
    yield
    reset()


def _pair(config: dict[str, Any] | None = None) -> tuple[AutoencoderKLWan, AutoencoderKLWan]:
    torch.manual_seed(0)
    reference = AutoencoderKLWan(**(config or CONFIG)).to(device=DEVICE, dtype=DTYPE).eval()
    return reference, copy.deepcopy(reference)


def _inputs(frames: int, config: dict[str, Any] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    config = config or CONFIG
    gen = torch.Generator().manual_seed(1)
    channels = config["in_channels"] // (config["patch_size"] or 1) ** 2
    pixels = (torch.rand(1, channels, frames, 64, 96, generator=gen) * 2 - 1).to(DEVICE, DTYPE)
    latent_frames = (frames - 1) // config["scale_factor_temporal"] + 1
    down = config["scale_factor_spatial"]
    latents = torch.randn(1, config["z_dim"], latent_frames, 64 // down, 96 // down, generator=gen)
    return pixels, latents.to(DEVICE, DTYPE)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.float(), expected.float()
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert torch.isfinite(actual.float()).all()
    rel = _rel_l2(actual, expected)
    assert rel < REL_L2, f"rel_l2={rel:.3e}"


@pytest.mark.parametrize("frames", [1, 5, 9, 17])
def test_decode_and_encode_match_diffusers(frames: int) -> None:
    reference, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    pixels, latents = _inputs(frames)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
        _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())


@pytest.mark.parametrize("kernel", ["auto", "portable"])
@pytest.mark.parametrize("frames", [1, 9])
def test_spatial_winograd_matches_diffusers(monkeypatch: pytest.MonkeyPatch, kernel: str, frames: int) -> None:
    """Spatial Winograd forced onto every eligible residual-block conv (the small config is below the production
    channel thresholds). "auto" takes the Blackwell kernels where they run; "portable" the cuBLAS path."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import wino_vae as wino_vae_module

    monkeypatch.setattr(wino_vae_module.WinoVaeCausalConv3d, "_spatial_selected", lambda *args: True)
    if kernel == "portable":
        monkeypatch.setattr(wino_vae_module, "sm100_wino_available", lambda: False)
    reference, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    assert fast.__dict__[entry._ATTR].model.decoder.mid_block.resnets[0].conv1.spatial_winograd
    pixels, latents = _inputs(frames)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
        _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())


def test_blackwell_kernels_inside_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """A production-width decoder (Cosmos3 / Wan2.2: 256 base channels) selects the Blackwell kernels by the model's own
    thresholds, no forcing: the tcgen05 spatial Winograd on the 512-channel levels and the fused conv on the
    256-channel level (frame width a multiple of 32)."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.kernels.blackwell import spatial as sm100_spatial

    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("the Blackwell (sm100) kernels run on B200 / GB200")
    if not sm100_spatial.sm100_wino_available():
        pytest.fail("Blackwell GPU, but the sm100 kernels do not import", pytrace=False)

    calls = {"sm100": 0, "fused": 0}

    def counted(name: str, fn):
        def wrapper(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls[name] += 1
            return fn(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(sm100_spatial, "wino_spatial_conv", counted("sm100", sm100_spatial.wino_spatial_conv))
    monkeypatch.setattr(
        sm100_spatial, "wino_spatial_conv_fused", counted("fused", sm100_spatial.wino_spatial_conv_fused)
    )
    config = dict(CONFIG, decoder_base_dim=256)
    reference, fast = _pair(config)
    assert install_wino_vae(fast, "decoder").installed
    gen = torch.Generator().manual_seed(1)
    latents = torch.randn(1, config["z_dim"], 3, 4, 8, generator=gen).to(DEVICE, DTYPE)  # 9 frames of 64x128
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
    assert calls["sm100"] > 0 and calls["fused"] > 0, calls


# Wan2.1 layout: plain (non-residual) blocks, no patchify, 3 pixel channels, 8x spatial compression.
WAN21_CONFIG: dict[str, Any] = dict(
    base_dim=16,
    z_dim=8,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    dropout=0.0,
    is_residual=False,
    in_channels=3,
    out_channels=3,
    patch_size=None,
    scale_factor_temporal=4,
    scale_factor_spatial=8,
    latents_mean=[0.0] * 8,
    latents_std=[1.0] * 8,
)


@pytest.mark.parametrize("frames", [1, 9])
def test_wan21_layout_is_closer_to_fp32_than_bf16_diffusers(frames: int) -> None:
    """Random weights through plain blocks put bf16 diffusers itself ~2.5e-2 off fp32, so the bar is fp32: WinoVae
    must be no further from it than the bf16 diffusers model is."""
    torch.manual_seed(0)
    fp32 = AutoencoderKLWan(**WAN21_CONFIG).to(DEVICE).eval()
    bf16 = copy.deepcopy(fp32).to(DTYPE)
    fast = copy.deepcopy(bf16)
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    pixels, latents = _inputs(frames, WAN21_CONFIG)
    with torch.inference_mode():
        for run in (
            lambda vae, dtype: vae.decode(latents.to(dtype)).sample,
            lambda vae, dtype: vae.encode(pixels.to(dtype)).latent_dist.mode(),
        ):
            expected = run(fp32, torch.float32).float()
            actual = run(fast, DTYPE)
            assert actual.shape == expected.shape and torch.isfinite(actual.float()).all()
            wino, diffusers = _rel_l2(actual, expected), _rel_l2(run(bf16, DTYPE), expected)
            assert wino <= 1.05 * diffusers, f"wino {wino:.3e} vs bf16 diffusers {diffusers:.3e}"


def test_the_wino_model_holds_the_vae_parameters() -> None:
    _, fast = _pair()
    assert install_wino_vae(fast, "decoder").installed
    model = fast.__dict__[entry._ATTR].model
    theirs = dict(fast.named_parameters())
    for name, param in model.named_parameters():
        assert param is theirs[name], name


def test_weight_updates_reach_the_wino_model() -> None:
    """The WinoVae holds the diffusers parameters, and every value it derives from a weight is rebuilt when the
    weight changes in place."""
    reference, fast = _pair()
    assert install_wino_vae(fast, "decoder").installed
    _, latents = _inputs(9)
    with torch.inference_mode():
        fast.decode(latents)
    with torch.no_grad():
        for vae in (reference, fast):
            for name, param in vae.named_parameters():
                if name.startswith("decoder.") and name.endswith("bias"):
                    param.add_(0.05)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)


def test_released_caches_follow_weights_copied_through_data() -> None:
    """A weight loader's ``param.data.copy_`` does not move the version counter the derived filters are keyed on; the
    release the worker runs after a weight update (and before a sleep) drops them, and the next call rebuilds them
    from the new weights."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae import (
        WinoVaeCausalConv3d,
        WinoVaeResample,
        WinoVaeResidualBlock,
    )

    def cached(model) -> dict[str, int]:
        """How many of each weight-derived cache are populated."""
        modules = list(model.modules())
        return {
            "conv": sum(bool(m._derived) for m in modules if isinstance(m, WinoVaeCausalConv3d)),
            "resample": sum(
                m._packed is not None or m._time_bias is not None for m in modules if isinstance(m, WinoVaeResample)
            ),
            "residual": sum(m._merged_bias is not None for m in modules if isinstance(m, WinoVaeResidualBlock)),
            "folded_tail": int(model._folded_tail is not None),
        }

    reference, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    model = fast.__dict__[entry._ATTR].model
    pixels, latents = _inputs(9)
    with torch.inference_mode():
        fast.decode(latents)
        fast.encode(pixels)
    assert all(cached(model).values()), cached(model)
    with torch.no_grad():
        for vae in (reference, fast):
            for param in vae.parameters():
                param.data.copy_(param.data * 1.25)
    vfp.vae_fast_paths()  # the registry as the worker has it after apply_vae_fast_paths
    pipeline = torch.nn.Module()
    pipeline.vae = fast
    vfp.release_vae_fast_path_caches(pipeline)
    assert not any(cached(model).values()), cached(model)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
        _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())


@pytest.mark.parametrize("level", ["lossless", "channels_last"])
def test_the_release_leaves_the_shared_levels_unchanged(level: str) -> None:
    """The worker's release (before a sleep, after a weight update) runs for every pipeline. A VAE on the Wan-family
    ``lossless`` / ``channels_last`` levels gives the same bytes after it as before, and follows updated weights."""
    from vllm_omni.platforms import current_omni_platform

    reference, fast = _pair()
    ctx = vfp.VaeFastPathContext(decode_level=level, encode_level=level, platform=current_omni_platform)
    fast_path = vfp.find_vae_fast_path(fast, level)
    assert fast_path is not None and fast_path is not WINO_VAE_FAST_PATH
    for component in entry.COMPONENTS:
        assert fast_path.install(fast, component, level, ctx).installed
    assert not is_wino_installed(fast, "decoder") and not is_wino_installed(fast, "encoder")
    pixels, latents = _inputs(9)
    pipeline = torch.nn.Module()
    pipeline.vae = fast
    with torch.inference_mode():
        video, mode = fast.decode(latents).sample, fast.encode(pixels).latent_dist.mode()
        vfp.release_vae_fast_path_caches(pipeline)
        assert torch.equal(fast.decode(latents).sample, video)
        assert torch.equal(fast.encode(pixels).latent_dist.mode(), mode)
    with torch.no_grad():
        for vae in (reference, fast):
            for param in vae.parameters():
                param.data.copy_(param.data * 1.25)
    vfp.release_vae_fast_path_caches(pipeline)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
        _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())


def test_a_failed_relayout_is_rolled_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """The weight relayout can run out of memory part way: the install declines and every conv gets its original
    tensors back (the same storage, not a copy), with no hooks or state left on the VAE."""
    _, fast = _pair()
    convs = [m for m in fast.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Conv3d))]
    before = {id(p): (p, p.data_ptr(), p.stride()) for conv in convs for p in conv.parameters(recurse=False)}
    original_to = torch.nn.Module.to
    calls = []

    def to(module, *args, **kwargs):
        calls.append(module)
        if len(calls) == 3:
            raise torch.OutOfMemoryError("injected: out of memory during the relayout")
        return original_to(module, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "to", to)
    report = install_wino_vae(fast, "decoder")
    monkeypatch.undo()
    assert not report.installed and "OutOfMemoryError" in (report.reason or ""), report
    assert len(calls) == 3  # two convs converted before the failure, so there was something to roll back
    for param, ptr, stride in before.values():
        assert param.data_ptr() == ptr and param.stride() == stride
    assert entry._ATTR not in fast.__dict__ and "_decode" not in fast.__dict__


@pytest.mark.parametrize("where", ["fp32 decoder conv", "post_quant_conv on the CPU"])
def test_install_checks_every_parameter_of_the_component(where: str) -> None:
    """One parameter of the component left in another dtype or on another device refuses that component at install
    (named), instead of failing the first request; the other component is unaffected."""
    _, fast = _pair()
    if where == "fp32 decoder conv":
        fast.decoder.conv_out.float()
        expected = "decoder.conv_out.weight is torch.float32"
    else:
        fast.post_quant_conv.cpu()
        expected = "post_quant_conv.weight is torch.bfloat16 on cpu"
    report = install_wino_vae(fast, "decoder")
    assert not report.installed and expected in (report.reason or ""), report
    assert install_wino_vae(fast, "encoder").installed


def test_a_failed_buffer_release_still_drops_the_derived_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """The release after a weight update forgets every weight-derived tensor before it frees buffers, so a failing
    buffer release (logged by the registry) cannot leave stale filters to serve the next call."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae import WinoVaeCausalConv3d

    _, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    model = fast.__dict__[entry._ATTR].model
    pixels, latents = _inputs(9)
    with torch.inference_mode():
        fast.decode(latents)
        fast.encode(pixels)
    convs = [m for m in model.modules() if isinstance(m, WinoVaeCausalConv3d)]
    assert any(conv._derived for conv in convs) and model._folded_tail is not None

    def failing_release(*args, **kwargs):
        raise RuntimeError("injected: event record failed")

    monkeypatch.setattr(model, "release_frame_buffers", failing_release)
    with pytest.raises(RuntimeError, match="injected"):
        entry.release_wino_vae_caches(fast)
    assert not any(conv._derived for conv in convs) and model._folded_tail is None


def test_ineligible_calls_take_the_reference_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Autograd and a spatially tiled decode run diffusers' own decode (on the channels-last weights the install
    left, so within tolerance of the reference rather than bitwise)."""
    reference, fast = _pair()
    assert install_wino_vae(fast, "decoder").installed
    model = fast.__dict__[entry._ATTR].model

    def refuse(*args, **kwargs):
        pytest.fail("WinoVae served the call")

    monkeypatch.setattr(model, "decode", refuse)
    _, latents = _inputs(5)
    for vae in (reference, fast):
        vae.enable_tiling(
            tile_sample_min_height=32,
            tile_sample_min_width=32,
            tile_sample_stride_height=16,
            tile_sample_stride_width=16,
        )
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
    fast.disable_tiling()
    reference.disable_tiling()
    with torch.enable_grad():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)


def test_a_batch_goes_through_wino() -> None:
    """WinoVae serves a batch one sample at a time (its fused kernels take one sample): no fallback to diffusers."""
    reference, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    model = fast.__dict__[entry._ATTR].model
    served: list[int] = []
    original = model.decode

    def counted(*args, **kwargs):
        served.append(1)
        return original(*args, **kwargs)

    model.decode = counted
    pixels, latents = _inputs(5)
    with torch.inference_mode():
        batch = torch.cat([latents, latents.flip(-1)])
        _assert_close(fast.decode(batch).sample, reference.decode(batch).sample)
        pixel_batch = torch.cat([pixels, pixels.flip(-1)])
        _assert_close(fast.encode(pixel_batch).latent_dist.mode(), reference.encode(pixel_batch).latent_dist.mode())
    assert len(served) == 2


def test_install_refuses_non_bf16_and_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(entry.logger, "warning", lambda msg, *args, **kwargs: warnings.append(msg % args))
    torch.manual_seed(0)
    fp32 = AutoencoderKLWan(**CONFIG).to(DEVICE).eval()
    report = install_wino_vae(fp32, "decoder")
    assert not report.installed and "bf16" in report.reason
    assert len(warnings) == 1 and "WinoVae decoder not installed" in warnings[0], warnings
    cpu = AutoencoderKLWan(**CONFIG).to(dtype=DTYPE).eval()
    report = install_wino_vae(cpu, "decoder")
    assert not report.installed and "CUDA" in report.reason
    assert not is_wino_installed(cpu, "decoder")


def test_install_refuses_widths_not_a_multiple_of_8() -> None:
    """The fused kernels move 8 bf16 channels per vector; such a VAE keeps its reference path."""
    torch.manual_seed(0)
    vae = AutoencoderKLWan(**dict(CONFIG, base_dim=12, decoder_base_dim=12)).to(DEVICE, DTYPE).eval()
    report = install_wino_vae(vae, "decoder")
    assert not report.installed and "multiple of 8" in report.reason
    assert not is_wino_installed(vae, "decoder")


def test_install_refuses_kernels_that_do_not_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CuTe DSL that imports but cannot build kernels is caught at install, not on the first request."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import wino_vae_kernels

    def broken(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("DSL too old")

    entry._compile_probe.cache_clear()
    monkeypatch.setattr(wino_vae_kernels, "rms_norm_silu", broken)
    try:
        _, vae = _pair()
        report = install_wino_vae(vae, "decoder")
        assert not report.installed and "failed to compile" in report.reason and "DSL too old" in report.reason
    finally:
        entry._compile_probe.cache_clear()


def test_row_layout_rejects_partial_vectors() -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.jit_norm import row_layout

    assert row_layout(16) == (1, 2)
    for channels in (0, 12, 100):
        with pytest.raises(ValueError, match="multiple of 8"):
            row_layout(channels)


def test_uninstall_restores_the_reference() -> None:
    reference, fast = _pair()
    layouts = {name: p.stride() for name, p in fast.named_parameters()}
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    uninstall_wino_vae(fast)
    assert not is_wino_installed(fast, "decoder") and not is_wino_installed(fast, "encoder")
    assert {name: p.stride() for name, p in fast.named_parameters()} == layouts
    _, latents = _inputs(5)
    with torch.inference_mode():
        assert torch.equal(fast.decode(latents).sample, reference.decode(latents).sample)


def test_uninstall_puts_back_only_what_wino_replaced() -> None:
    """Installation is per component: a decoder-only install leaves an instance ``_encode`` (a compiled encoder,
    say) alone, and uninstalling puts back exactly the instance attributes the install replaced."""
    _, fast = _pair()

    def compiled_encode(x):
        raise AssertionError("not called here")

    fast._encode = compiled_encode
    assert install_wino_vae(fast, "decoder").installed
    assert fast.__dict__["_encode"] is compiled_encode
    uninstall_wino_vae(fast)
    assert fast.__dict__["_encode"] is compiled_encode and "_decode" not in fast.__dict__

    # Both halves over the compiled encoder: the encoder wrapper replaces it while installed, uninstall restores it.
    assert install_wino_vae(fast, "decoder").installed and install_wino_vae(fast, "encoder").installed
    assert fast.__dict__["_encode"] is not compiled_encode
    uninstall_wino_vae(fast)
    assert fast.__dict__["_encode"] is compiled_encode and "_decode" not in fast.__dict__


def test_the_patched_decoder_hand_off_keeps_the_encoder_and_the_prior_decode() -> None:
    """When the reference spatial-shard decode patches the decoder, WinoVae lets go of the decoder only: the
    instance ``_decode`` it replaced comes back and the encoder stays on WinoVae."""
    _, fast = _pair()
    prior_decode = fast._decode  # a bound method stored on the instance, as a wrapper from elsewhere would be
    fast._decode = prior_decode
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    encode_wrapper = fast.__dict__["_encode"]
    entry._drop_patched_decoder(fast, fast.__dict__[entry._ATTR])
    assert fast.__dict__["_decode"] is prior_decode and fast.__dict__["_encode"] is encode_wrapper
    assert not is_wino_installed(fast, "decoder") and is_wino_installed(fast, "encoder")


def test_an_explicit_chunk_size_applies_whichever_half_installs_first() -> None:
    _, fast = _pair()
    assert install_wino_vae(fast, "decoder").installed
    model = fast.__dict__[entry._ATTR].model
    assert model.encode_chunk_frames == 12
    assert install_wino_vae(fast, "encoder", encode_chunk_frames=4).installed
    assert model.encode_chunk_frames == 4
    assert install_wino_vae(fast, "encoder").installed and model.encode_chunk_frames == 4  # None keeps it
    with pytest.raises(ValueError, match="positive multiple of 4"):
        install_wino_vae(fast, "encoder", encode_chunk_frames=6)
    assert model.encode_chunk_frames == 4
    assert install_wino_vae(fast, "decoder", encode_chunk_frames=8).installed  # idempotent, still applies
    assert model.encode_chunk_frames == 8


def test_a_refused_install_keeps_the_chunk_size() -> None:
    """An encoder-only stage: the refused decoder install must not change the working encoder's pass length."""
    _, fast = _pair()
    assert install_wino_vae(fast, "encoder", encode_chunk_frames=4).installed
    model = fast.__dict__[entry._ATTR].model
    fast.decoder = None  # the stage pruned the decoder
    report = install_wino_vae(fast, "decoder", encode_chunk_frames=16)
    assert not report.installed and model.encode_chunk_frames == 4


def test_registry_installs_wino_only_for_the_wino_level() -> None:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.platforms import current_omni_platform

    pipeline = torch.nn.Module()
    _, pipeline.vae = _pair()
    assert vfp.find_vae_fast_path(pipeline.vae, "wino") is WINO_VAE_FAST_PATH
    assert vfp.find_vae_fast_path(pipeline.vae, "lossless") is not WINO_VAE_FAST_PATH
    vfp.apply_vae_fast_paths(
        pipeline,
        OmniDiffusionConfig(vae_fast_path="wino", vae_encode_fast_path="lossless"),
        platform=current_omni_platform,
    )
    assert is_wino_installed(pipeline.vae, "decoder")
    assert not is_wino_installed(pipeline.vae, "encoder")


def test_encode_chunk_frames_reaches_the_wino_model() -> None:
    """``wino_encode_chunk_frames`` sets WinoVae's encoder pass length; the encode stays within tolerance."""
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.platforms import current_omni_platform

    reference, fast = _pair()
    pipeline = torch.nn.Module()
    pipeline.vae = fast
    vfp.apply_vae_fast_paths(
        pipeline,
        OmniDiffusionConfig(vae_fast_path="off", vae_encode_fast_path="wino", wino_encode_chunk_frames=4),
        platform=current_omni_platform,
    )
    assert fast.__dict__[entry._ATTR].model.encode_chunk_frames == 4
    pixels, _ = _inputs(17)
    with torch.inference_mode():
        _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())


@pytest.mark.parametrize("encode", [True, False])
def test_a_stage_with_one_half_gets_wino_for_that_half(encode: bool) -> None:
    """``retain_stage_components`` (a disaggregated Wan stage) drops one half; WinoVae serves the other."""
    from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan

    torch.manual_seed(0)
    reference = DistributedAutoencoderKLWan(**CONFIG).to(device=DEVICE, dtype=DTYPE).eval()
    fast = copy.deepcopy(reference)
    fast.retain_stage_components(encode=encode)
    kept, pruned = ("encoder", "decoder") if encode else ("decoder", "encoder")
    assert install_wino_vae(fast, kept).installed
    report = install_wino_vae(fast, pruned)
    assert not report.installed and pruned in report.reason
    model = fast.__dict__[entry._ATTR].model
    assert getattr(model, pruned) is None
    pixels, latents = _inputs(5)
    with torch.inference_mode():
        if encode:
            _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())
        else:
            _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)


def test_frame_buffers_are_freed_after_a_call() -> None:
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae.wino_vae import WinoVaeCausalConv3d

    _, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    model = fast.__dict__[entry._ATTR].model
    pixels, latents = _inputs(9)
    with torch.inference_mode():
        fast.decode(latents)
        fast.encode(pixels)
    convs = [m for m in model.modules() if isinstance(m, WinoVaeCausalConv3d)]
    assert convs and all(conv.frame_buffer.tensor is None for conv in convs)


@pytest.mark.parametrize("when", ["installed before", "installed after"])
def test_a_forward_hook_or_custom_forward_keeps_the_reference_path(when: str) -> None:
    """WinoVae binds the parameters but runs its own modules, so a hook on one of the VAE's modules (here one that
    changes conv_out's output) would never run: a call with one takes the reference path, and an install with one is
    refused. The same for a replaced forward."""
    reference, fast = _pair()
    _, latents = _inputs(5)

    def shift(module, args, output):
        return output + 0.25

    if when == "installed before":
        assert install_wino_vae(fast, "decoder").installed
    for vae in (reference, fast):
        vae.decoder.conv_out.register_forward_hook(shift)
    if when == "installed after":
        report = install_wino_vae(fast, "decoder")
        assert not report.installed and "decoder.conv_out has forward hooks" in (report.reason or ""), report
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)

    _, custom = _pair()
    custom.decoder.conv_out.forward = lambda x, cache_x=None: x
    report = install_wino_vae(custom, "decoder")
    assert not report.installed and "decoder.conv_out has a custom forward" in (report.reason or ""), report


def test_inference_tensor_weights_are_refused() -> None:
    """The derived filters key on the weights' version counters, which inference tensors do not carry."""
    torch.manual_seed(0)
    with torch.inference_mode():
        vae = AutoencoderKLWan(**CONFIG).to(DEVICE, DTYPE).eval()
    report = install_wino_vae(vae, "decoder")
    assert not report.installed and "inference tensor" in (report.reason or ""), report


def test_each_half_is_judged_on_its_own_parameters() -> None:
    """A decoder install looks at the decoder's parameters: an encoder left in fp32 (the VAE's first parameters)
    does not refuse it, and the encoder install is refused for its own."""
    reference, fast = _pair()
    fast.encoder.float()
    fast.quant_conv.float()
    assert install_wino_vae(fast, "decoder").installed
    report = install_wino_vae(fast, "encoder")
    assert not report.installed and "torch.float32" in (report.reason or ""), report
    _, latents = _inputs(5)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)


def test_only_installed_halves_hold_the_vae_parameters() -> None:
    """An encoder-only install holds no decoder parameter (the VAE may replace them, as the reference spatial-shard
    decode does, and WinoVae must not keep the old ones alive); a later decoder install adds the decoder."""
    import gc
    import weakref

    reference, fast = _pair()
    assert install_wino_vae(fast, "encoder").installed
    model = fast.__dict__[entry._ATTR].model
    assert model.decoder is None and model.post_quant_conv is None
    old = weakref.ref(fast.decoder.conv_out.weight)
    fast.decoder.conv_out = copy.deepcopy(fast.decoder.conv_out)
    gc.collect()
    assert old() is None
    assert install_wino_vae(fast, "decoder").installed
    theirs = dict(fast.named_parameters())
    assert dict(model.named_parameters()).keys() == theirs.keys()
    for name, param in model.named_parameters():
        assert param is theirs[name], name
    pixels, latents = _inputs(5)
    with torch.inference_mode():
        _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
        _assert_close(fast.encode(pixels).latent_dist.mode(), reference.encode(pixels).latent_dist.mode())


def test_a_failed_call_leaves_no_activations_in_the_causal_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    _, fast = _pair()
    for component in entry.COMPONENTS:
        assert install_wino_vae(fast, component).installed
    model = fast.__dict__[entry._ATTR].model
    pixels, latents = _inputs(9)

    def fail(*args, **kwargs):
        raise RuntimeError("injected: failed after the first chunk")

    monkeypatch.setattr(model, "_video_for", fail)  # the fused output path sizes the video after the first chunk
    with torch.inference_mode(), pytest.raises(RuntimeError, match="injected"):
        fast.decode(latents)
    assert all(entry is None for entry in model._feat_map)
    monkeypatch.undo()

    encoder_forward, calls = model.encoder.forward, []

    def second_chunk_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            fail()
        return encoder_forward(*args, **kwargs)

    monkeypatch.setattr(model.encoder, "forward", second_chunk_fails)
    with torch.inference_mode(), pytest.raises(RuntimeError, match="injected"):
        fast.encode(pixels)
    assert len(calls) == 2 and all(entry is None for entry in model._enc_feat_map)


def test_a_block_takes_one_temporal_order_for_both_of_its_widths(monkeypatch: pytest.MonkeyPatch) -> None:
    """The temporal Winograd norm's frame ring must fit in shared memory, which depends on the order and the width: a
    block takes the highest order that fits at both of its widths, and when no order fits (a 168-channel width needs
    more than a B200 has even at order 2) it takes the frame-buffer or eager path. Each case decodes like the
    reference."""
    from vllm_omni.diffusion.distributed.autoencoders.wino_vae import wino_vae as wino_vae_module

    cuda = torch.device("cuda")
    assert wino_vae_module.temporal_order_for(8, (16, 32), cuda) == 4
    reference, fast = _pair()
    assert install_wino_vae(fast, "decoder").installed
    model = fast.__dict__[entry._ATTR].model
    widths = sorted(
        {m.gamma.shape[0] for m in model.decoder.modules() if isinstance(m, wino_vae_module.WinoVaeRMSNorm)}
    )
    served: list[int] = []
    winograd = wino_vae_module.WinoVaeResidualBlock._forward_winograd

    def counted(self, x, feat_cache, feat_idx, frames, order):
        served.append(order)
        return winograd(self, x, feat_cache, feat_idx, frames, order)

    monkeypatch.setattr(wino_vae_module.WinoVaeResidualBlock, "_forward_winograd", counted)
    _, latents = _inputs(9)
    # (order-4 limit, order-2 limit) on the width; each case runs the decode.
    cases = [(limit, widths[-1]) for limit in widths[:-1]] + [(0, widths[0]), (0, 0)]
    for limit4, limit2 in cases:

        def fits(order, c, device, limit4=limit4, limit2=limit2):
            return c <= (limit4 if order == 4 else limit2)

        monkeypatch.setattr(wino_vae_module, "winograd_order_fits", fits)
        expected = 4 if widths[-1] <= limit4 else 2 if widths[-1] <= limit2 else None
        assert wino_vae_module.temporal_order_for(8, (widths[0], widths[-1]), cuda) == expected
        assert wino_vae_module.temporal_order_for(8, (widths[0], widths[0]), cuda) == (
            4 if widths[0] <= limit4 else 2 if widths[0] <= limit2 else None
        )
        served.clear()
        with torch.inference_mode():
            _assert_close(fast.decode(latents).sample, reference.decode(latents).sample)
        if limit2 == 0:
            assert not served, served  # no order fits anywhere: no block took temporal Winograd
        else:
            assert served and set(served) <= {2, 4}, served

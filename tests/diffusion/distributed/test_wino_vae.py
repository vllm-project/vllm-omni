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
    """WinoVae runs a batch of several samples itself (its eager paths): no fallback to diffusers."""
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
    assert served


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

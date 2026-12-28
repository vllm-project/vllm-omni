# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the Wan VAE decoder fast path installer and its exact PyTorch fallbacks."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from functools import wraps
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLWan
from torch import nn

from tests.diffusion.distributed.wan_vae_fastpath_helpers import (  # noqa: F401
    original_wan_rms_norm,
    unpatched_wan_rms_norm,
)
from vllm_omni.diffusion import registry as registry_module
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    DistributedAutoencoderKLWan,
    OmniAutoencoderKLWan,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    REPORT_ATTR,
    decode_frames,
    install_wan_vae_fastpath,
    is_encoder_installed,
    is_installed,
    uninstall_wan_vae_fastpath,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as fastpath_forwards

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.diffusion,
    pytest.mark.usefixtures("unpatched_wan_rms_norm"),
]

TINY_RESIDUAL = dict(
    base_dim=8,
    decoder_base_dim=8,
    z_dim=4,
    dim_mult=[1, 1],
    num_res_blocks=1,
    temperal_downsample=[False, True],
    is_residual=True,
)
TINY_RESIDUAL_PATCH2 = dict(TINY_RESIDUAL, patch_size=2, in_channels=12, out_channels=12)
TINY_WAN21 = dict(
    base_dim=8,
    z_dim=4,
    dim_mult=[1, 2],
    num_res_blocks=1,
    temperal_downsample=[False, True],
    is_residual=False,
)
CONFIGS = {
    "residual": TINY_RESIDUAL,
    "residual_patch2": TINY_RESIDUAL_PATCH2,
    "wan21": TINY_WAN21,
}


def _build_pair(config: dict, dtype: torch.dtype) -> tuple[AutoencoderKLWan, AutoencoderKLWan]:
    torch.manual_seed(0)
    reference = AutoencoderKLWan(**config).eval().to(dtype)
    candidate = AutoencoderKLWan(**config).eval().to(dtype)
    candidate.load_state_dict(reference.state_dict())
    return reference, candidate


@pytest.mark.parametrize("config_name", sorted(CONFIGS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("frames", [1, 3])
@pytest.mark.parametrize("latent_hw", [(6, 8), (1, 1)])
def test_lossless_fallback_paths_are_bitwise_exact(
    config_name: str, dtype: torch.dtype, frames: int, latent_hw: tuple[int, int]
) -> None:
    """Without CUDA every kernel declines, so this exercises the restructured PyTorch paths.

    With 1x1 latents every contiguous activation also passes the channels-last
    contiguity check, which must not change the layout the convolutions see.
    """
    config = CONFIGS[config_name]
    reference, candidate = _build_pair(config, dtype)
    report = install_wan_vae_fastpath(candidate, level="lossless")
    assert report.installed, report
    assert report.fused_silu_dtypes == ()

    torch.manual_seed(1)
    latents = torch.randn(1, config["z_dim"], frames, *latent_hw).to(dtype)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    assert actual.stride() == expected.stride()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("config_name", sorted(CONFIGS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_frames_matches_reference_decode(config_name: str, dtype: torch.dtype) -> None:
    config = CONFIGS[config_name]
    reference, candidate = _build_pair(config, dtype)
    install_wan_vae_fastpath(candidate)
    for frames in (1, 2, 4):
        torch.manual_seed(2)
        latents = torch.randn(1, config["z_dim"], frames, 6, 8).to(dtype)
        with torch.no_grad():
            expected = reference._decode(latents, return_dict=False)[0]
            actual = decode_frames(candidate, latents)
        assert actual.stride() == expected.stride()
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_omni_wan_vae_decode_override_is_bitwise_exact(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    reference = AutoencoderKLWan(**TINY_RESIDUAL_PATCH2).eval().to(dtype)
    candidate = OmniAutoencoderKLWan(**TINY_RESIDUAL_PATCH2).eval().to(dtype)
    candidate.load_state_dict(reference.state_dict())
    latents = torch.randn(1, 4, 3, 6, 8).to(dtype)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        before_install = candidate.decode(latents, return_dict=False)[0]
        install_wan_vae_fastpath(candidate)
        actual = candidate.decode(latents, return_dict=False)[0]
        as_dict = candidate.decode(latents).sample
    # The Omni wrapper runs bf16 decode under autocast (also on CPU), so compare
    # the override against the same wrapper before installation, and against the
    # plain diffusers decode only where no autocast is involved.
    assert actual.stride() == before_install.stride()
    assert torch.equal(actual, before_install)
    assert torch.equal(as_dict, before_install)
    if dtype is torch.float32:
        assert torch.equal(before_install, expected)

    # Tiling still dispatches to the diffusers implementation.
    candidate.use_tiling = True
    candidate.tile_sample_min_height = candidate.tile_sample_min_width = 16
    candidate.tile_sample_stride_height = candidate.tile_sample_stride_width = 16
    reference.use_tiling = True
    reference.tile_sample_min_height = reference.tile_sample_min_width = 16
    reference.tile_sample_stride_height = reference.tile_sample_stride_width = 16
    with torch.no_grad():
        expected_tiled = reference.decode(latents, return_dict=False)[0]
        actual_tiled = candidate.decode(latents, return_dict=False)[0]
    if dtype is torch.float32:
        assert torch.equal(actual_tiled, expected_tiled)
    assert actual_tiled.shape == expected_tiled.shape


def test_omni_wan_vae_decode_preserves_autograd() -> None:
    torch.manual_seed(0)
    reference = AutoencoderKLWan(**TINY_RESIDUAL).eval()
    candidate = OmniAutoencoderKLWan(**TINY_RESIDUAL).eval()
    candidate.load_state_dict(reference.state_dict())
    install_wan_vae_fastpath(candidate)

    reference_latents = torch.randn(1, 4, 2, 6, 8, requires_grad=True)
    candidate_latents = reference_latents.detach().clone().requires_grad_()
    expected = reference.decode(reference_latents, return_dict=False)[0]
    actual = candidate.decode(candidate_latents, return_dict=False)[0]

    torch.testing.assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(candidate_latents.grad, reference_latents.grad)


def test_install_is_idempotent_and_reversible() -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    keys_before = set(vae.state_dict())
    report = install_wan_vae_fastpath(vae)
    assert report.installed and is_installed(vae)
    assert report.patched["WanDecoder3d"] == 1
    assert report.patched["WanCausalConv3d"] > 1
    assert report.patched["WanRMS_norm"] > 1
    assert set(vae.state_dict()) == keys_before
    assert "forward" in vae.decoder.__dict__

    assert install_wan_vae_fastpath(vae) is report
    assert install_wan_vae_fastpath(vae, level="channels_last") is report  # warns, keeps the first level

    uninstall_wan_vae_fastpath(vae)
    assert not is_installed(vae)
    assert "forward" not in vae.decoder.__dict__
    assert all("forward" not in module.__dict__ for module in vae.decoder.modules())
    assert all(fastpath_forwards.CFG_ATTR not in module.__dict__ for module in vae.decoder.modules())


@torch.no_grad()
@pytest.mark.parametrize("failure_stage", ["binding", "conversion", "report"])
def test_failed_install_restores_original_state(failure_stage: str, monkeypatch) -> None:
    installer = importlib.import_module(install_wan_vae_fastpath.__module__)
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    # Preserve mixed original layouts, an existing forward, gradients and a
    # buffer: Module.to can replace tensors as well as change their storage.
    vae.decoder.conv_in.to(memory_format=torch.channels_last_3d)
    vae.decoder.forward = vae.decoder.forward
    setattr(vae.decoder, fastpath_forwards.CFG_ATTR, object())
    vae.decoder.conv_out.weight.grad = torch.randn_like(vae.decoder.conv_out.weight)
    vae.post_quant_conv.register_buffer("rollback_probe", torch.randn(2, 3, 4, 5, 6))
    attributes = {
        module: {
            name: module.__dict__[name] for name in ("forward", fastpath_forwards.CFG_ATTR) if name in module.__dict__
        }
        for module in vae.modules()
    }
    parameters = dict(vae.named_parameters())
    buffers = dict(vae.named_buffers())
    gradients = {name: parameter.grad for name, parameter in parameters.items()}
    tensors = [*parameters.values(), *buffers.values(), *(grad for grad in gradients.values() if grad is not None)]
    originals = [(tensor, tensor.data_ptr(), tensor.stride(), tensor.clone()) for tensor in tensors]
    latents = torch.randn(1, 4, 2, 6, 8)
    expected = vae.decode(latents, return_dict=False)[0]

    with monkeypatch.context() as patch:
        if failure_stage == "binding":
            conv_type = type(vae.post_quant_conv)
            original_setattr: Callable[..., None] = conv_type.__setattr__

            def fail_binding(module, name, value):
                original_setattr(module, name, value)
                if module is vae.post_quant_conv and name == fastpath_forwards.CFG_ATTR:
                    raise RuntimeError("injected installation failure")

            patch.setattr(conv_type, "__setattr__", fail_binding)
        elif failure_stage == "conversion":
            original_to = vae.post_quant_conv.to

            def fail_conversion(*args, **kwargs):
                original_to(*args, **kwargs)
                assert vae.decoder.conv_out.weight.is_contiguous(memory_format=torch.channels_last_3d)
                raise torch.OutOfMemoryError("injected installation failure")

            patch.setattr(vae.post_quant_conv, "to", fail_conversion)
        else:
            original_info = installer.logger.info

            def fail_report(message, *args, **kwargs):
                if message.startswith("Wan VAE fast path (%s) installed"):
                    assert is_installed(vae)
                    raise RuntimeError("injected installation failure")
                original_info(message, *args, **kwargs)

            patch.setattr(installer.logger, "info", fail_report)

        with pytest.raises(RuntimeError, match="injected installation failure"):
            install_wan_vae_fastpath(vae, level="channels_last")

    assert not is_installed(vae)
    assert not hasattr(vae, REPORT_ATTR)
    assert not hasattr(vae, installer._UNDO_ATTR)
    for module, original in attributes.items():
        actual = {
            name: module.__dict__[name] for name in ("forward", fastpath_forwards.CFG_ATTR) if name in module.__dict__
        }
        assert actual == original
    assert all(dict(vae.named_parameters())[name] is parameter for name, parameter in parameters.items())
    assert all(dict(vae.named_buffers())[name] is buffer for name, buffer in buffers.items())
    assert all(parameters[name].grad is grad for name, grad in gradients.items())
    for tensor, pointer, strides, values in originals:
        assert tensor.data_ptr() == pointer
        assert tensor.stride() == strides
        assert torch.equal(tensor, values)
    uninstall_wan_vae_fastpath(vae)  # Safe and unnecessary after automatic rollback.
    assert torch.equal(vae.decode(latents, return_dict=False)[0], expected)
    assert install_wan_vae_fastpath(vae, level="channels_last").installed
    uninstall_wan_vae_fastpath(vae)


def test_load_state_dict_after_install_updates_patched_modules() -> None:
    reference, candidate = _build_pair(TINY_RESIDUAL, torch.float32)
    install_wan_vae_fastpath(candidate)
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.mul_(0.5)
    candidate.load_state_dict(reference.state_dict())
    latents = torch.randn(1, 4, 2, 6, 8)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    assert torch.equal(actual, expected)


def test_channels_last_level_converts_conv_weights_and_restores_them() -> None:
    reference, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    report = install_wan_vae_fastpath(vae, level="channels_last")
    assert report.installed and report.channels_last
    conv3d = [m for m in vae.decoder.modules() if isinstance(m, nn.Conv3d)]
    conv2d = [m for m in vae.decoder.modules() if isinstance(m, nn.Conv2d)]
    assert conv3d and conv2d
    assert all(m.weight.is_contiguous(memory_format=torch.channels_last_3d) for m in conv3d)
    assert all(m.weight.is_contiguous(memory_format=torch.channels_last) for m in conv2d)
    assert vae.post_quant_conv.weight.is_contiguous(memory_format=torch.channels_last_3d)
    latents = torch.randn(1, 4, 2, 6, 8)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        out = vae.decode(latents, return_dict=False)[0]
    # One temporal upsampler: 1 + 2 output frames for 2 latent frames.
    assert expected.shape == (1, 3, 3, 12, 16)
    assert out.shape == expected.shape
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)

    uninstall_wan_vae_fastpath(vae)
    assert all(m.weight.is_contiguous() for m in conv3d + conv2d)


@torch.no_grad()
@pytest.mark.parametrize("assign", [False, True])
def test_uninstall_restores_mixed_layouts_and_keeps_weight_updates(assign: bool) -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    convs = [module for module in vae.decoder.modules() if isinstance(module, (nn.Conv2d, nn.Conv3d))]
    convs.append(vae.post_quant_conv)
    for index, conv in enumerate(convs):
        if index % 3 == 1:
            conv.to(memory_format=torch.channels_last_3d if isinstance(conv, nn.Conv3d) else torch.channels_last)
        elif index % 3 == 2:
            conv.weight.data = conv.weight.data.transpose(-1, -2)
    vae.post_quant_conv.register_buffer("layout_probe", torch.randn(2, 3, 4, 5, 6).transpose(-1, -2))
    vae.decoder.conv_out.weight.grad = torch.randn_like(vae.decoder.conv_out.weight)
    grad_strides = vae.decoder.conv_out.weight.grad.stride()
    strides = {name: tensor.stride() for name, tensor in vae.state_dict().items()}
    # An explicit alias is safe to replace, but must remain an instance
    # attribute after uninstall, with its exact original identity.
    original_forward = vae.decoder.forward
    vae.decoder.forward = original_forward
    original_cfg = object()
    setattr(vae.decoder, fastpath_forwards.CFG_ATTR, original_cfg)

    assert install_wan_vae_fastpath(vae, level="channels_last").installed
    updated = {name: tensor.contiguous() + 0.25 for name, tensor in vae.state_dict().items()}
    vae.load_state_dict(updated, assign=assign)
    uninstall_wan_vae_fastpath(vae)

    assert vae.decoder.__dict__["forward"] is original_forward
    assert getattr(vae.decoder, fastpath_forwards.CFG_ATTR) is original_cfg
    for name, tensor in vae.state_dict().items():
        assert tensor.stride() == strides[name], name
        assert torch.equal(tensor, updated[name]), name
    if not assign:
        assert vae.decoder.conv_out.weight.grad.stride() == grad_strides


@torch.no_grad()
@pytest.mark.parametrize("level", ["lossless", "channels_last"])
@pytest.mark.parametrize(
    "target",
    [
        "decoder",
        "decoder.conv_in",
        "decoder.up_blocks.0.upsampler",
        "decoder.up_blocks.0.upsampler.resample",
        "decoder.up_blocks.0.upsampler.resample.1",
        "decoder.up_blocks.0.avg_shortcut",
        "decoder.norm_out",
        "decoder.nonlinearity",
        "post_quant_conv",
    ],
)
def test_installer_declines_forward_wrappers_it_would_bypass(target: str, level: str) -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    module = vae.get_submodule(target)
    original_forward = module.forward
    calls = []

    @wraps(original_forward)
    def wrapped(*args, **kwargs):
        calls.append(True)
        return original_forward(*args, **kwargs)

    module.forward = wrapped
    originals = {name: (tensor.data_ptr(), tensor.stride()) for name, tensor in vae.state_dict().items()}
    report = install_wan_vae_fastpath(vae, level=level)
    assert not report.installed and target in report.reason and "custom forward" in report.reason
    assert not is_installed(vae) and not hasattr(vae, REPORT_ATTR)
    assert all(fastpath_forwards.CFG_ATTR not in child.__dict__ for child in vae.modules())
    assert {name: (tensor.data_ptr(), tensor.stride()) for name, tensor in vae.state_dict().items()} == originals
    uninstall_wan_vae_fastpath(vae)
    assert module.forward is wrapped
    vae.decode(torch.randn(1, 4, 2, 6, 8))
    assert calls


@torch.no_grad()
@pytest.mark.parametrize("pre_hook", [False, True])
def test_installer_keeps_hooks_on_convolutions_it_would_inline(pre_hook: bool) -> None:
    reference, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    calls = []

    def hook(*args):
        calls.append(True)

    handles = [
        conv.register_forward_pre_hook(hook) if pre_hook else conv.register_forward_hook(hook)
        for conv in (reference.decoder.conv_in, vae.decoder.conv_in)
    ]
    try:
        latents = torch.randn(1, 4, 2, 6, 8)
        expected = reference.decode(latents).sample
        reference_calls = len(calls)
        calls.clear()
        assert install_wan_vae_fastpath(vae).installed
        assert torch.equal(vae.decode(latents).sample, expected)
        assert len(calls) == reference_calls > 0
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def test_installer_preserves_wrappers_and_hooks_on_modules_it_still_calls() -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    original_forward = vae.decoder.mid_block.forward
    wrapper_calls = []
    hook_calls = []

    def wrapped(*args, **kwargs):
        wrapper_calls.append(True)
        return original_forward(*args, **kwargs)

    def hook(*args):
        hook_calls.append(True)

    vae.decoder.mid_block.forward = wrapped
    handle = vae.decoder.register_forward_hook(hook)
    try:
        latents = torch.randn(1, 4, 2, 6, 8)
        expected = vae.decode(latents).sample
        wrapper_calls.clear()
        hook_calls.clear()
        assert install_wan_vae_fastpath(vae).installed
        actual = vae.decode(latents).sample
        assert torch.equal(actual, expected)
        assert len(wrapper_calls) == len(hook_calls) == 2
        uninstall_wan_vae_fastpath(vae)
        assert vae.decoder.mid_block.forward is wrapped
    finally:
        handle.remove()


def test_installer_refuses_unsupported_targets(monkeypatch) -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)

    assert install_wan_vae_fastpath(vae, level="off").installed is False
    assert not is_installed(vae)

    vae.distributed_executor = SimpleNamespace(parallel_mode="spatial_shard_height", parallel_size=2, group=None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    report = install_wan_vae_fastpath(vae)
    assert not report.installed and "deferred" in report.reason
    assert vae._vllm_omni_wan_spatial_fastpath_level == "lossless"
    assert not install_wan_vae_fastpath(vae, level="off").installed
    assert not hasattr(vae, "_vllm_omni_wan_spatial_fastpath_level")
    del vae.distributed_executor

    report = install_wan_vae_fastpath(nn.Linear(2, 2))
    assert not report.installed and "AutoencoderKLWan" in report.reason

    with pytest.raises(ValueError, match="vae_fast_path"):
        install_wan_vae_fastpath(vae, level="bogus")


@pytest.mark.parametrize(("batch", "frames"), [(1, 1), (1, 2), (2, 1)])
def test_resample_views_keep_channels_last_recognizable(batch: int, frames: int) -> None:
    """Regression (channels_last level): ``reshape`` gives a size-1 batch dim a stride the layout heuristic rejects."""
    import torch.nn.functional as F

    x = torch.randn(batch, 8, frames, 6, 10).contiguous(memory_format=torch.channels_last_3d)
    merged = fastpath_forwards._merge_batch_and_frames(x, channels_last=True)
    reference = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, 8, 6, 10)
    assert merged.data_ptr() == x.data_ptr()
    assert torch.equal(merged, reference)
    upsampled = F.interpolate(merged, scale_factor=(2.0, 2.0), mode="nearest-exact")
    assert upsampled.stride(1) == 1, "nearest upsample must keep channels_last for the following Conv2d"
    assert torch.equal(upsampled, F.interpolate(reference.contiguous(), scale_factor=(2.0, 2.0), mode="nearest-exact"))

    split = fastpath_forwards._split_batch_and_frames(upsampled, batch, frames, channels_last=True)
    assert split.shape == (batch, 8, frames, 12, 20)
    assert split.data_ptr() == upsampled.data_ptr()
    assert split.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(split, upsampled.view(batch, frames, 8, 12, 20).permute(0, 2, 1, 3, 4))

    plain = torch.randn(batch, 8, frames, 6, 10)
    assert torch.equal(
        fastpath_forwards._merge_batch_and_frames(plain, channels_last=True),
        plain.permute(0, 2, 1, 3, 4).reshape(-1, 8, 6, 10),
    )


@pytest.mark.parametrize(("batch", "frames"), [(1, 1), (1, 2), (2, 1)])
@pytest.mark.parametrize(("height", "width"), [(6, 10), (1, 1)])
@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last_3d])
def test_lossless_resample_views_keep_upstream_strides(
    batch: int, frames: int, height: int, width: int, memory_format: torch.memory_format
) -> None:
    """The lossless level reproduces upstream's strides, which pick the next convolution's kernel.

    Channels-last activations and 1x1 ones (whose contiguous strides also pass
    ``is_contiguous(memory_format=torch.channels_last_3d)``) are not re-laid out.
    """
    x = torch.randn(batch, 8, frames, height, width).contiguous(memory_format=memory_format)
    merged = fastpath_forwards._merge_batch_and_frames(x)
    reference = x.permute(0, 2, 1, 3, 4).reshape(batch * frames, 8, height, width)
    assert merged.stride() == reference.stride()
    assert torch.equal(merged, reference)

    conv_out = torch.randn(batch * frames, 8, 2 * height, 2 * width)
    if memory_format == torch.channels_last_3d:
        conv_out = conv_out.contiguous(memory_format=torch.channels_last)
    split = fastpath_forwards._split_batch_and_frames(conv_out, batch, frames)
    reference = conv_out.view(batch, frames, 8, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)
    assert split.data_ptr() == conv_out.data_ptr()
    assert split.stride() == reference.stride()

    time_conv_out = torch.randn(batch, 16, frames, height, width).contiguous(memory_format=memory_format)
    interleaved = fastpath_forwards._interleave_time(time_conv_out, batch, 8, frames, height, width)
    halves = time_conv_out.reshape(batch, 2, 8, frames, height, width)
    reference = torch.stack((halves[:, 0], halves[:, 1]), 3).reshape(batch, 8, 2 * frames, height, width)
    assert interleaved.stride() == reference.stride()
    assert torch.equal(interleaved, reference)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 2])
def test_lossless_resample_matches_upstream_for_channels_last_input(dtype: torch.dtype, batch: int) -> None:
    """A channels-last activation (e.g. from a channels-last latent) leaves the upsampler in upstream's layout.

    With a single batch element, upstream's ``reshape`` gives the batch dimension
    a stride that ATen does not treat as channels-last, so its ``Conv2d`` runs
    NCHW; the CPU convolution is layout-sensitive too.
    """
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample

    torch.manual_seed(0)
    resample = WanResample(16, mode="upsample3d", upsample_out_dim=16).eval().to(dtype)
    expected_cache, actual_cache = [None], [None]
    # The first chunk skips the time convolution ("Rep"); later chunks interleave it.
    for _ in range(3):
        x = torch.randn(batch, 16, 1, 6, 10).to(dtype).contiguous(memory_format=torch.channels_last_3d)
        expected = WanResample.forward(resample, x, feat_cache=expected_cache, feat_idx=[0])
        actual = fastpath_forwards.resample_forward(resample, x, actual_cache, [0])
        assert actual.stride() == expected.stride()
        assert torch.equal(actual, expected)


def test_suggests_channels_last_matches_aten() -> None:
    """The port picks the layout ATen's ``F.pad`` allocates, including for ambiguous strides."""
    import torch.nn.functional as F

    from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath._utils import suggests_channels_last

    candidates = []
    for batch, height, width in [(1, 6, 10), (3, 6, 10), (1, 1, 1), (3, 1, 1), (1, 1, 5)]:
        image = torch.randn(batch, 8, height, width)
        video = torch.randn(batch, 8, 2, height, width)
        frame = torch.randn(batch, 8, 1, height, width).contiguous(memory_format=torch.channels_last_3d)
        channels_last_video = video.contiguous(memory_format=torch.channels_last_3d)
        candidates += [
            image,
            image.contiguous(memory_format=torch.channels_last),
            video,
            channels_last_video,
            channels_last_video[:, :, 1:],
            video.permute(0, 2, 1, 3, 4).contiguous().permute(0, 2, 1, 3, 4),
            frame,
            # Upstream's merge of a single channels-last frame.
            frame.permute(0, 2, 1, 3, 4).reshape(batch, 8, height, width),
        ]
    for x in candidates:
        # Padding every spatial dimension makes the two output layouts distinguishable.
        padded = F.pad(x, (1, 1) * (x.dim() - 2))
        assert suggests_channels_last(x) == (padded.stride(1) == 1), (tuple(x.shape), x.stride())


@torch.no_grad()
def test_pending_conv_bias_is_added_exactly_when_no_kernel_consumes_it() -> None:
    """Without the channels-last kernel the un-added conv bias is applied with ATen's rounding."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        norm = WanRMS_norm(8, images=False).to(dtype)
        act = nn.SiLU()
        x = torch.randn(1, 8, 2, 4, 4).to(dtype)
        bias = torch.randn(8).to(dtype)
        biased = x.clone()
        biased.add_(bias.view(1, -1, 1, 1, 1))
        expected = act(norm(biased))
        assert torch.equal(fastpath_forwards._norm_act(norm, act, x, pending_bias=bias), expected)
        setattr(norm, fastpath_forwards.CFG_ATTR, fastpath_forwards.FastPathConfig(channels_last=True))
        assert torch.equal(fastpath_forwards._norm_act(norm, act, x, pending_bias=bias), expected)
        out = fastpath_forwards.rms_norm_fastpath(norm, x, bias=bias)
        assert out is not None and torch.equal(out, norm(biased))


@torch.no_grad()
def test_resample_return_bias_is_none_without_kernels() -> None:
    """On CPU the Conv2d keeps its bias, so the up block adds nothing twice."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanResample, WanResidualUpBlock

    torch.manual_seed(0)
    resample = WanResample(8, mode="upsample2d").eval()
    assert fastpath_forwards._is_upsample_conv_pair(resample.resample)
    assert not fastpath_forwards._is_upsample_conv_pair(WanResample(8, mode="downsample2d").resample)
    x = torch.randn(1, 8, 2, 6, 10)
    out, bias = fastpath_forwards.resample_forward(resample, x, [None], [0], return_bias=True)
    assert bias is None
    assert torch.equal(out, WanResample.forward(resample, x, feat_cache=[None], feat_idx=[0]))

    # First chunk of a temporal up block: one input frame, the time conv is skipped ("Rep").
    block = WanResidualUpBlock(8, 8, num_res_blocks=1, temperal_upsample=True, up_flag=True).eval()
    for module in block.modules():
        setattr(module, fastpath_forwards.CFG_ATTR, fastpath_forwards.FastPathConfig())
    x = torch.randn(1, 8, 1, 6, 10)
    cache_len = 6
    expected = WanResidualUpBlock.forward(block, x, feat_cache=[None] * cache_len, feat_idx=[0], first_chunk=True)
    actual = fastpath_forwards.residual_up_block_forward(
        block, x, feat_cache=[None] * cache_len, feat_idx=[0], first_chunk=True
    )
    assert torch.equal(actual, expected)


def test_upsample_forward_only_fuses_nearest_2x() -> None:
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanUpsample

    assert fastpath_forwards._is_nearest_2x(WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"))
    assert fastpath_forwards._is_nearest_2x(WanUpsample(scale_factor=2, mode="nearest"))
    assert not fastpath_forwards._is_nearest_2x(WanUpsample(scale_factor=(2.0, 3.0), mode="nearest-exact"))
    assert not fastpath_forwards._is_nearest_2x(WanUpsample(scale_factor=(2.0, 2.0), mode="bilinear"))
    assert not fastpath_forwards._is_nearest_2x(WanUpsample(size=(12, 20), mode="nearest-exact"))

    module = WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact")
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(3, 8, 6, 10).to(dtype)
        for layout in (torch.contiguous_format, torch.channels_last):
            x = x.contiguous(memory_format=layout)
            expected = WanUpsample.forward(module, x)
            actual = fastpath_forwards.upsample_forward(module, x)
            assert actual.stride() == expected.stride()
            assert torch.equal(actual, expected)


@torch.no_grad()
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_vae_substitute_is_not_matched(dtype: torch.dtype, monkeypatch) -> None:
    from diffusers.models.autoencoders import autoencoder_kl_wan

    from vllm_omni.diffusion.models.wan2_2.norm import RMSNormVAE

    assert not fastpath_forwards.is_diffusers_rms_norm(RMSNormVAE(8, images=False))
    _, vae = _build_pair(TINY_RESIDUAL, dtype)
    assert fastpath_forwards.is_diffusers_rms_norm(vae.decoder.norm_out)

    # Production Wan pipelines use this substitute. The installer must leave
    # its different epsilon/upcast behavior intact while optimizing the rest.
    monkeypatch.setattr(autoencoder_kl_wan, "WanRMS_norm", RMSNormVAE)
    reference, candidate = _build_pair(TINY_RESIDUAL, dtype)
    report = install_wan_vae_fastpath(candidate)
    assert report.installed
    assert "WanRMS_norm" not in report.patched
    assert "RMSNormVAE" not in report.patched
    assert "forward" not in candidate.decoder.norm_out.__dict__
    latents = torch.randn(1, 4, 3, 6, 8).to(dtype)
    expected = reference.decode(latents, return_dict=False)[0]
    actual = candidate.decode(latents, return_dict=False)[0]
    assert torch.equal(actual, expected)


@torch.no_grad()
def test_rms_norm_fastpath_declines_tensor_bias_and_dtype_mismatch() -> None:
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    norm = WanRMS_norm(8, images=False, bias=True)
    assert fastpath_forwards.rms_norm_fastpath(norm, torch.randn(1, 8, 1, 4, 4)) is None

    norm = WanRMS_norm(8, images=False)
    assert fastpath_forwards.rms_norm_fastpath(norm, torch.randn(1, 8, 1, 4, 4).to(torch.bfloat16)) is None

    x = torch.randn(1, 8, 2, 4, 4)
    out = fastpath_forwards.rms_norm_fastpath(norm, x)
    assert out is not None and torch.equal(out, norm(x))


def test_rms_norm_forward_preserves_autograd() -> None:
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    torch.manual_seed(0)
    reference = WanRMS_norm(8, images=False)
    candidate = WanRMS_norm(8, images=False)
    candidate.load_state_dict(reference.state_dict())
    reference_input = torch.randn(1, 8, 1, 4, 4, requires_grad=True)
    candidate_input = reference_input.detach().clone().requires_grad_()

    expected = reference(reference_input)
    assert fastpath_forwards.rms_norm_fastpath(candidate, candidate_input) is None
    actual = fastpath_forwards.rms_norm_forward(candidate, candidate_input)
    torch.testing.assert_close(actual, expected)

    expected.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(candidate_input.grad, reference_input.grad)
    torch.testing.assert_close(candidate.gamma.grad, reference.gamma.grad)


def test_omni_diffusion_config_validates_vae_fast_path(mocker) -> None:
    mocker.patch("vllm_omni.diffusion.data.get_model_path", side_effect=lambda model, revision: model)
    assert OmniDiffusionConfig(model="x").vae_fast_path == "lossless"
    assert OmniDiffusionConfig(model="x", vae_fast_path="channels_last").vae_fast_path == "channels_last"
    with pytest.raises(ValueError, match="vae_fast_path"):
        OmniDiffusionConfig(model="x", vae_fast_path="fast")


class _StubPipeline(nn.Module):
    def __init__(self, vae: nn.Module) -> None:
        super().__init__()
        self.vae = vae


@pytest.mark.parametrize("device_type", ["cuda", "xpu", "musa"])
@pytest.mark.parametrize(("level", "expected"), [("lossless", True), ("channels_last", True), ("off", False)])
def test_registry_hook_installs_on_supported_platform(mocker, device_type: str, level: str, expected: bool) -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    platform = mocker.Mock()
    platform.is_cuda.return_value = device_type == "cuda"
    platform.is_xpu.return_value = device_type == "xpu"
    platform.is_musa.return_value = device_type == "musa"
    platform.is_npu.return_value = False
    mocker.patch.object(registry_module, "current_omni_platform", platform)

    registry_module._apply_vae_fast_paths_if_enabled(_StubPipeline(vae), SimpleNamespace(vae_fast_path=level))
    assert is_installed(vae) is expected
    if expected:
        assert getattr(vae, REPORT_ATTR).level == level


@pytest.mark.parametrize(
    "level,parallel_size", [(None, 1), ("off", 1), ("lossless", 4), ("channels_last", 1), ("channels_last", 4)]
)
@torch.inference_mode()
def test_single_gpu_spatial_fallback_preserves_fastpath(mocker, level, parallel_size):
    vae = DistributedAutoencoderKLWan(**TINY_RESIDUAL).eval()
    vae.use_tiling = True
    vae.distributed_executor = SimpleNamespace(
        parallel_mode="spatial_shard_width", parallel_size=parallel_size, group=None
    )
    # Also cover a multi-rank request whose actual process group has one rank.
    mocker.patch("torch.distributed.is_initialized", return_value=True)
    mocker.patch("torch.distributed.get_world_size", return_value=1)
    platform = mocker.patch.object(registry_module, "current_omni_platform")
    platform.is_cuda.return_value = True
    # Spell out the negative too: a bare Mock answers every is_*() truthily.
    platform.is_npu.return_value = False
    config = SimpleNamespace() if level is None else SimpleNamespace(vae_fast_path=level)
    registry_module._apply_vae_fast_paths_if_enabled(_StubPipeline(vae), config)
    selected = "lossless" if level is None else level
    assert not vae.is_distributed_enabled()
    assert not hasattr(vae, "_vllm_omni_wan_spatial_fastpath_level")
    assert is_installed(vae) is (selected != "off")
    if selected != "off":
        assert getattr(vae, REPORT_ATTR).level == selected
        assert vae.decoder.conv_in.weight.is_contiguous(memory_format=torch.channels_last_3d) is (
            selected == "channels_last"
        )
    assert torch.isfinite(vae.decode(torch.randn(1, 4, 2, 4, 4)).sample).all()


def test_partial_spatial_group_installs_tile_fastpath(monkeypatch):
    vae = DistributedAutoencoderKLWan(**TINY_RESIDUAL).eval()
    vae.distributed_executor = SimpleNamespace(parallel_mode="spatial_shard_width", parallel_size=2, group=None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 4)
    assert not vae._spatial_shard_decode_enabled(torch.empty(1, 4, 1, 4, 4))
    assert install_wan_vae_fastpath(vae, level="channels_last").installed


def test_registry_hook_supports_npu_and_skips_other_platforms_and_non_wan_vaes(mocker) -> None:
    _, vae = _build_pair(TINY_RESIDUAL, torch.float32)
    platform = mocker.Mock()
    platform.is_cuda.return_value = False
    platform.is_xpu.return_value = False
    platform.is_musa.return_value = False
    platform.is_npu.return_value = True
    mocker.patch.object(registry_module, "current_omni_platform", platform)
    registry_module._apply_vae_fast_paths_if_enabled(_StubPipeline(vae), SimpleNamespace(vae_fast_path="lossless"))
    assert is_installed(vae)
    assert set(getattr(vae, REPORT_ATTR).patched) == {"WanCausalConv3d"}
    assert not is_encoder_installed(vae)

    uninstall_wan_vae_fastpath(vae)
    registry_module._apply_vae_fast_paths_if_enabled(_StubPipeline(vae), SimpleNamespace(vae_fast_path="channels_last"))
    assert not is_installed(vae)

    platform.is_npu.return_value = False
    registry_module._apply_vae_fast_paths_if_enabled(_StubPipeline(vae), SimpleNamespace(vae_fast_path="lossless"))
    assert not is_installed(vae)

    platform.is_cuda.return_value = True
    other = nn.Linear(2, 2)
    registry_module._apply_vae_fast_paths_if_enabled(_StubPipeline(other), SimpleNamespace(vae_fast_path="lossless"))
    assert not hasattr(other, REPORT_ATTR)


@pytest.mark.parametrize("decode_level", ["off", "lossless", "channels_last"])
@pytest.mark.parametrize("encode_level", ["off", "lossless", "channels_last"])
def test_registry_encoder_decoder_settings_are_independent(mocker, decode_level, encode_level) -> None:
    from tests.diffusion.distributed.test_wan_vae_encoder_fastpath import CONFIG

    vae = AutoencoderKLWan(**CONFIG).eval()
    platform = mocker.Mock()
    platform.is_cuda.return_value = True
    platform.is_xpu.return_value = False
    platform.is_npu.return_value = False
    mocker.patch.object(registry_module, "current_omni_platform", platform)
    registry_module._apply_vae_fast_paths_if_enabled(
        _StubPipeline(vae), SimpleNamespace(vae_fast_path=decode_level, vae_encode_fast_path=encode_level)
    )
    assert is_installed(vae) == (decode_level != "off")
    assert is_encoder_installed(vae) == (encode_level != "off")


@pytest.mark.parametrize("failed_component", ["encoder", "decoder"])
def test_registry_component_failure_does_not_disable_other_component(mocker, failed_component) -> None:
    from tests.diffusion.distributed.test_wan_vae_encoder_fastpath import CONFIG
    from vllm_omni.diffusion.distributed.autoencoders import wan_vae_fastpath

    vae = AutoencoderKLWan(**CONFIG).eval()
    platform = mocker.Mock()
    platform.is_cuda.return_value = True
    platform.is_xpu.return_value = False
    platform.is_npu.return_value = False
    mocker.patch.object(registry_module, "current_omni_platform", platform)
    install_name = "install_wan_vae_encoder_fastpath" if failed_component == "encoder" else "install_wan_vae_fastpath"
    mocker.patch.object(wan_vae_fastpath, install_name, side_effect=RuntimeError("injected failure"))
    registry_module._apply_vae_fast_paths_if_enabled(
        _StubPipeline(vae), SimpleNamespace(vae_fast_path="lossless", vae_encode_fast_path="lossless")
    )
    assert is_encoder_installed(vae) == (failed_component != "encoder")
    assert is_installed(vae) == (failed_component != "decoder")


@pytest.mark.parametrize("level", ["lossless", "channels_last"])
def test_decoder_spatial_probe_policy_is_scoped_and_reversible(level: str) -> None:
    vae = AutoencoderKLWan(**TINY_RESIDUAL).eval()
    assert install_wan_vae_fastpath(vae, level=level).installed
    for module in vae.decoder.modules():
        if type(module) is fastpath_forwards.WanCausalConv3d:
            cfg = getattr(module, fastpath_forwards.CFG_ATTR)
            assert cfg.verify_spatial_padding == (level == "lossless" or module is vae.decoder.conv_out)
    assert not hasattr(vae.encoder, fastpath_forwards.CFG_ATTR)
    uninstall_wan_vae_fastpath(vae)
    assert all(not hasattr(module, fastpath_forwards.CFG_ATTR) for module in vae.modules())


@torch.no_grad()
def test_decode_releases_previous_chunk_before_next_decoder_call() -> None:
    import weakref

    chunks: list[weakref.ReferenceType[torch.Tensor]] = []

    class Decoder:
        temperal_upsample: list[bool] = []

        def __call__(self, x, **kwargs):
            assert all(ref() is None for ref in chunks)
            result = x.clone()
            chunks.append(weakref.ref(result))
            return result

    vae = SimpleNamespace(
        clear_cache=lambda: None,
        post_quant_conv=lambda x: x,
        config=SimpleNamespace(patch_size=None),
        decoder=Decoder(),
        _feat_map=[],
    )
    latents = torch.rand(1, 2, 3, 2, 2)
    torch.testing.assert_close(decode_frames(vae, latents), latents, rtol=0, atol=0)
    assert all(ref() is None for ref in chunks)


@pytest.mark.parametrize(
    ("device_type", "channels_last", "expected"),
    [
        ("cuda", False, True),
        ("cuda", True, True),
        ("xpu", False, False),
        ("xpu", True, True),
        ("musa", False, False),
        ("musa", True, True),
    ],
)
def test_kernel_devices_and_conv_bias_deferral_policy(
    mocker, device_type: str, channels_last: bool, expected: bool
) -> None:
    """Verify kernel device admission and per-backend convolution-bias deferral."""
    from vllm_omni.diffusion.layers import vae_norm_epilogue as rn

    owner = nn.Identity()
    setattr(owner, fastpath_forwards.CFG_ATTR, fastpath_forwards.FastPathConfig(channels_last=channels_last))
    fake_tensor = mocker.Mock(spec=torch.Tensor)
    fake_tensor.device = torch.device("meta")
    mocker.patch.object(fake_tensor, "device", mocker.Mock(spec=torch.device, type=device_type))
    assert rn.on_kernel_device(fake_tensor) is True
    assert fastpath_forwards._may_defer_conv_bias(owner, fake_tensor) is expected
    assert rn.on_kernel_device(torch.empty(1, device="cpu")) is False


@pytest.mark.parametrize(
    "exc,expected",
    [
        # Ascend reports exhaustion as a plain RuntimeError, the way
        # vllm_omni/platforms/npu already recognises it.
        (RuntimeError("NPU out of memory. Tried to allocate 2.00 GiB"), True),
        (RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"), True),
        (torch.OutOfMemoryError("allocator"), True),
        # XPU's Level Zero markers do not carry the phrase, so they stay listed.
        (RuntimeError("native error: UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY"), True),
        (RuntimeError("UR_RESULT_ERROR_OUT_OF_RESOURCES"), True),
        # Anything else must still propagate out of the probe.
        (RuntimeError("shape mismatch"), False),
        (ValueError("out of memory"), False),
    ],
)
def test_device_oom_classifier_covers_every_backend_that_declines_a_probe(exc, expected) -> None:
    assert fastpath_forwards.is_device_oom(exc) is expected

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the family-based Wan VAE fast path: Qwen-Image and Qwen-Image-2.1 share the Wan forwards."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from diffusers.models.autoencoders import AutoencoderKLQwenImage, AutoencoderKLWan
from torch import nn

from tests.diffusion.distributed.wan_vae_fastpath_helpers import (  # noqa: F401
    original_wan_rms_norm,
    unpatched_wan_rms_norm,
)
from vllm_omni.diffusion import registry as registry_module
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
    ENCODER_REPORT_ATTR,
    REPORT_ATTR,
    find_family,
    install_wan_vae_encoder_fastpath,
    install_wan_vae_fastpath,
    register_family,
    uninstall_wan_vae_encoder_fastpath,
    uninstall_wan_vae_fastpath,
)
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import families as fam
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import forwards as fp
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import install as install_module
from vllm_omni.diffusion.models.qwen_image.autoencoder_kl_qwenimage import (
    AutoencoderKLQwenImage as OmniAutoencoderKLQwenImage,
)
from vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
    pytest.mark.diffusion,
    pytest.mark.usefixtures("unpatched_wan_rms_norm"),
]


TINY_QWEN_IMAGE = dict(
    base_dim=8,
    z_dim=4,
    dim_mult=[1, 2],
    num_res_blocks=1,
    temperal_downsample=[False, True],
    latents_mean=[0.0] * 4,
    latents_std=[1.0] * 4,
)


def _qwen_image(dtype: torch.dtype) -> nn.Module:
    return AutoencoderKLQwenImage(**TINY_QWEN_IMAGE)


def _qwen_image_layered(dtype: torch.dtype) -> nn.Module:
    return OmniAutoencoderKLQwenImage(**TINY_QWEN_IMAGE)


def _qwen_image_21(dtype: torch.dtype) -> nn.Module:
    return AutoencoderKLQwenImage21(
        base_dim=8,
        decoder_base_dim=12,
        z_dim=4,
        dim_mult=[1, 2, 2],
        num_res_blocks=1,
        temperal_downsample=[False, False],
        is_residual=True,
        in_channels=4,
        out_channels=4,
        latents_mean=[0.0] * 4,
        latents_std=[1.0] * 4,
        scale_factor_spatial=None,
        scale_factor_temporal=None,
    )


# name -> (builder, image channels, spatial compression, latent frames)
BUILDERS = {
    "qwen_image": (_qwen_image, 3, 2, 2),
    "qwen_image_layered": (_qwen_image_layered, 3, 2, 2),
    "qwen_image_21": (_qwen_image_21, 4, 4, 1),
}


def _build_pair(name: str, dtype: torch.dtype) -> tuple[nn.Module, nn.Module]:
    builder = BUILDERS[name][0]
    torch.manual_seed(0)
    reference = builder(dtype)
    with torch.no_grad():
        for module in reference.modules():
            if type(module).__name__.endswith("RMS_norm"):
                module.gamma.uniform_(0.5, 1.5)  # away from the all-ones init, so a dropped gamma shows
    reference = reference.eval().to(dtype)
    candidate = builder(dtype).eval().to(dtype)
    candidate.load_state_dict(reference.state_dict())
    return reference, candidate


@pytest.fixture(params=[False, True], ids=["fallbacks", "kernel_paths"])
def kernel_paths(request, monkeypatch):
    """``kernel_paths`` runs the fast-path forwards on CPU, where each device kernel declines to its exact fallback."""
    if request.param:
        monkeypatch.setattr(fp, "_kernels_allowed", lambda x: not torch.is_grad_enabled())
        # CPU convolutions add the bias inside the accumulator, like oneDNN on XPU, so follow the XPU rule: defer
        # a conv bias to the next kernel only under the tolerance-based channels_last level.
        monkeypatch.setattr(
            fp,
            "_may_defer_conv_bias",
            lambda owner, x: getattr(getattr(owner, fp.CFG_ATTR, None), "channels_last", False),
        )
    return request.param


def _force_fused_silu(vae: nn.Module, dtype: torch.dtype) -> None:
    # The installer enables the fused SiLU epilogue only where it is proven exact on a kernel device.
    for module in vae.modules():
        cfg = getattr(module, fp.CFG_ATTR, None)
        if cfg is not None:
            setattr(module, fp.CFG_ATTR, replace(cfg, fused_silu_dtypes=frozenset({dtype})))


def test_families_resolve_by_vae_class():
    assert find_family(AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 1])).name == "wan"
    assert find_family(_qwen_image(torch.float32)).name == "qwen_image"
    assert find_family(_qwen_image_layered(torch.float32)).name == "qwen_image_layered"
    assert find_family(_qwen_image_21(torch.float32)).name == "qwen_image_21"
    assert find_family(nn.Linear(2, 2)) is None


@pytest.mark.parametrize("name", sorted(BUILDERS))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lossless_decode_and_encode_are_bitwise_exact(name: str, dtype: torch.dtype, kernel_paths: bool) -> None:
    _, channels, compression, frames = BUILDERS[name]
    reference, candidate = _build_pair(name, dtype)
    decoder = install_wan_vae_fastpath(candidate, level="lossless")
    encoder = install_wan_vae_encoder_fastpath(candidate, level="lossless")
    assert decoder.installed and decoder.family == name, decoder
    assert encoder.installed and encoder.family == name, encoder
    if kernel_paths:
        _force_fused_silu(candidate, dtype)
    torch.manual_seed(1)
    latents = torch.randn(1, 4, frames, 6, 8).to(dtype)
    pixel_frames = 1 if frames == 1 else 1 + 4 * (frames - 1)
    image = torch.randn(1, channels, pixel_frames, 6 * compression, 8 * compression).to(dtype)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
        expected_z = reference.encode(image).latent_dist.mode()
        actual_z = candidate.encode(image).latent_dist.mode()
    assert torch.equal(actual, expected)
    assert torch.equal(actual_z, expected_z)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_lossless_binds_the_family_roles(name: str) -> None:
    _, candidate = _build_pair(name, torch.float32)
    patched = install_wan_vae_fastpath(candidate, level="lossless").patched
    family = find_family(candidate)
    for cls in (family.decoder, family.causal_conv, family.residual_block, family.resample, family.upsample):
        assert patched.get(cls.__name__, 0) > 0, (cls.__name__, patched)
    if family.rms_norm is not None:
        assert family.rms_norm.__name__ in patched
    else:  # its norm has other numerics and keeps its own forward
        assert not any(name.endswith("RMS_norm") for name in patched)
    assert family.attention_block.__name__ not in patched  # chunked attention is channels_last only


def test_qwen_image_decoder_does_not_pass_first_chunk(kernel_paths: bool) -> None:
    # QwenImageUpBlock.forward takes no ``first_chunk``; the decode above would raise TypeError if it were passed.
    _, candidate = _build_pair("qwen_image", torch.float32)
    install_wan_vae_fastpath(candidate, level="lossless")
    assert not getattr(candidate.decoder, fp.CFG_ATTR).up_blocks_take_first_chunk
    with torch.no_grad():
        candidate.decode(torch.randn(1, 4, 2, 4, 4), return_dict=False)


def test_single_frame_conv_probes_padding_once_per_shape(monkeypatch, kernel_paths: bool) -> None:
    if not kernel_paths:
        pytest.skip("the probe runs on the kernel path only")
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    install_wan_vae_fastpath(candidate, level="lossless")
    calls = []
    real = fp._equal_on_random_operands

    def counting(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(fp, "_equal_on_random_operands", counting)
    conv = candidate.decoder.conv_in
    x = torch.randn(1, conv.in_channels, 1, 6, 8)
    with torch.no_grad():
        conv(x)
        conv(x)
        monkeypatch.setattr(fp, "_equal_on_random_operands", lambda *a: False)
        conv(torch.randn(1, conv.in_channels, 1, 5, 7))  # new shape, declined verdict: pre-padded input
    assert len(calls) == 1


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_channels_last_is_close(name: str, kernel_paths: bool) -> None:
    _, channels, compression, frames = BUILDERS[name]
    reference, candidate = _build_pair(name, torch.float32)
    decoder = install_wan_vae_fastpath(candidate, level="channels_last")
    install_wan_vae_encoder_fastpath(candidate, level="channels_last")
    family = find_family(candidate)
    if family.chunked_attention:
        assert decoder.patched[family.attention_block.__name__] == 1
    torch.manual_seed(1)
    latents = torch.randn(1, 4, frames, 6, 8)
    pixel_frames = 1 if frames == 1 else 1 + 4 * (frames - 1)
    image = torch.randn(1, channels, pixel_frames, 6 * compression, 8 * compression)
    with torch.no_grad():
        torch.testing.assert_close(
            candidate.decode(latents, return_dict=False)[0],
            reference.decode(latents, return_dict=False)[0],
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            candidate.encode(image).latent_dist.mode(),
            reference.encode(image).latent_dist.mode(),
            atol=1e-4,
            rtol=1e-4,
        )


def test_chunked_attention_matches_sdpa() -> None:
    q, k, v = (torch.randn(1, 1, 37, 16) for _ in range(3))
    torch.testing.assert_close(
        fp._chunked_attention(q, k, v, rows=8),
        nn.functional.scaled_dot_product_attention(q, k, v),
        atol=1e-5,
        rtol=1e-5,
    )


def test_chunked_attention_fp16_scores_do_not_overflow() -> None:
    # Unscaled, every score is 384 * 20 * 20 = 153600, beyond the fp16 maximum of 65504.
    q = torch.full((1, 1, 16, 384), 20.0)
    k = q.clone()
    v = torch.randn(1, 1, 16, 384)
    out = fp._chunked_attention(q.half(), k.half(), v.half(), rows=8)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), nn.functional.scaled_dot_product_attention(q, k, v), atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_uninstall_restores_forwards_and_layouts(name: str) -> None:
    _, candidate = _build_pair(name, torch.float32)
    conv = candidate.decoder.conv_in
    install_wan_vae_fastpath(candidate, level="channels_last")
    install_wan_vae_encoder_fastpath(candidate, level="channels_last")
    uninstall_wan_vae_fastpath(candidate)
    uninstall_wan_vae_encoder_fastpath(candidate)
    assert REPORT_ATTR not in candidate.__dict__ and ENCODER_REPORT_ATTR not in candidate.__dict__
    for module in candidate.modules():
        assert "forward" not in module.__dict__ and fp.CFG_ATTR not in module.__dict__
    assert conv.weight.is_contiguous()


def test_custom_forward_is_refused() -> None:
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    candidate.decoder.conv_in.forward = lambda x, cache_x=None: x
    report = install_wan_vae_fastpath(candidate, level="lossless")
    assert not report.installed and "custom forward" in report.reason


def test_registering_a_family_is_all_a_new_implementation_needs(monkeypatch) -> None:
    layered = next(f for f in fam.families() if f.name == "qwen_image_layered")
    monkeypatch.setattr(fam, "_FAMILIES", [f for f in fam._FAMILIES if f is not layered])
    fam._role_types.cache_clear()
    reference, candidate = _build_pair("qwen_image_layered", torch.float32)
    assert not install_wan_vae_fastpath(candidate, level="lossless").installed
    register_family(layered)
    assert install_wan_vae_fastpath(candidate, level="lossless").installed
    latents = torch.randn(1, 4, 2, 6, 8)
    with torch.no_grad():
        assert torch.equal(
            candidate.decode(latents, return_dict=False)[0], reference.decode(latents, return_dict=False)[0]
        )
    fam._role_types.cache_clear()


def test_registry_installs_on_qwen_vaes(monkeypatch) -> None:
    monkeypatch.setattr(registry_module.current_omni_platform, "is_xpu", lambda: True)
    for name in sorted(BUILDERS):
        model = nn.Module()
        model.vae = _build_pair(name, torch.float32)[1]
        registry_module._apply_vae_fast_paths_if_enabled(
            model, SimpleNamespace(vae_fast_path="lossless", vae_encode_fast_path="channels_last")
        )
        assert getattr(model.vae, REPORT_ATTR).family == name
        assert getattr(model.vae, ENCODER_REPORT_ATTR).level == "channels_last"


def test_most_specific_family_wins_and_lazy_families_keep_earlier_registrations(monkeypatch) -> None:
    class MyQwenVae(AutoencoderKLQwenImage):
        pass

    builtin = next(f for f in fam.families() if f.name == "qwen_image")
    mine = replace(builtin, name="my_qwen", vaes=(MyQwenVae,))
    monkeypatch.setattr(fam, "_FAMILIES", list(fam._FAMILIES))
    register_family(mine)
    # Registered after `qwen_image` but for a subclass: an instance of the subclass gets it either way.
    assert fam.find_family(MyQwenVae(**TINY_QWEN_IMAGE)) is mine
    assert fam.find_family(AutoencoderKLQwenImage(**TINY_QWEN_IMAGE)) is builtin
    monkeypatch.setattr(fam, "_FAMILIES", [mine, *(f for f in fam._FAMILIES if f is not mine)])
    assert fam.find_family(MyQwenVae(**TINY_QWEN_IMAGE)) is mine  # registration order does not matter

    # A family registered before the lazy built-ins load is not replaced by the built-in of the same name.
    users = replace(builtin, vaes=(MyQwenVae,))
    monkeypatch.setattr(fam, "_FAMILIES", [f for f in fam._FAMILIES if f.name in ("wan",)])
    monkeypatch.setattr(fam, "_PENDING_FAMILIES", list(fam._LAZY_FAMILIES))
    register_family(users)
    assert [f for f in fam.families() if f.name == "qwen_image"] == [users]

    # A differently named family for a built-in's class, registered before first use, is not shadowed by it.
    other = replace(builtin, name="my_other_qwen")
    monkeypatch.setattr(fam, "_FAMILIES", [f for f in fam._FAMILIES if f.name in ("wan",)])
    monkeypatch.setattr(fam, "_PENDING_FAMILIES", list(fam._LAZY_FAMILIES))
    register_family(other)
    assert fam.find_family(AutoencoderKLQwenImage(**TINY_QWEN_IMAGE)) is other
    fam._role_types.cache_clear()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fp32_channel_norm_is_the_upcast_reduction_and_probes_once(monkeypatch, dtype: torch.dtype) -> None:
    from vllm_omni.diffusion.layers import vae_rms_norm as vrn

    monkeypatch.setattr(vrn, "_FP32_NORM_VERDICTS", {})
    x = torch.randn(1, 96, 2, 5, 7).to(dtype)
    expected = x.float().norm(2, 1, keepdim=True)
    probes = []
    probe = vrn._fp32_norm_probe

    def counting_probe(t):
        probes.append(True)
        return probe(t)

    monkeypatch.setattr(vrn, "_fp32_norm_probe", counting_probe)
    for _ in range(2):
        assert torch.equal(vrn.fp32_channel_norm(x, probe=True).view(torch.int32), expected.view(torch.int32))
    assert len(probes) == 1  # one verdict per (device, dtype, shape, layout)

    # A backend whose direct reduction differs keeps the upcast; a probe that does not fit records nothing.
    monkeypatch.setattr(vrn, "_FP32_NORM_VERDICTS", {})
    monkeypatch.setattr(vrn, "_fp32_norm_probe", lambda t: False)
    assert torch.equal(vrn.fp32_channel_norm(x, probe=True).view(torch.int32), expected.view(torch.int32))
    monkeypatch.setattr(vrn, "_FP32_NORM_VERDICTS", {})
    monkeypatch.setattr(vrn, "_fp32_norm_probe", lambda t: None)
    assert torch.equal(vrn.fp32_channel_norm(x, probe=True).view(torch.int32), expected.view(torch.int32))
    assert not vrn._FP32_NORM_VERDICTS


def test_fp32_channel_norm_traces_under_fullgraph_compile(monkeypatch) -> None:
    from vllm_omni.diffusion.layers import vae_rms_norm as vrn

    monkeypatch.setattr(vrn, "_FP32_NORM_VERDICTS", {})  # a shape no eager call has probed
    x = torch.randn(1, 96, 2, 5, 7).to(torch.bfloat16)
    compiled = torch.compile(vrn.fp32_channel_norm, fullgraph=True, backend="eager")
    out = compiled(x, probe=True)
    assert torch.equal(out.view(torch.int32), x.float().norm(2, 1, keepdim=True).view(torch.int32))
    assert not vrn._FP32_NORM_VERDICTS  # nothing probed while tracing


def test_family_lookup_never_imports_a_model_package() -> None:
    """Built-in vLLM-Omni families come from already imported modules; a lookup does not import them."""
    import subprocess
    import sys

    # Only the delta matters: importing ``vllm_omni`` itself pulls in some of ``diffusion.models`` (e.g.
    # ``models.interface`` via the attention schedule), which is not the fast path's doing.
    code = """
import sys
import vllm_omni  # its own eager imports settle first
from diffusers.models.autoencoders import AutoencoderKLWan
models = lambda: {m for m in sys.modules if m.startswith("vllm_omni.diffusion.models.")}
before = models()
from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import families as fam
names = lambda: sorted(f.name for f in fam.families())
assert names() == ["qwen_image", "wan"], names()
assert models() == before, f"the fast path imported {sorted(models() - before)}"
import vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21  # what owning such a VAE implies
assert names() == ["qwen_image", "qwen_image_21", "wan"], names()
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


def test_reference_norm_keeps_its_reduction_and_never_probes(monkeypatch) -> None:
    """Without the fast path, ``rms_norm_fastpath`` must read the reduction it always read: no probe, no upcast."""
    from vllm_omni.diffusion.layers import vae_rms_norm as vrn

    monkeypatch.setattr(vrn, "_FP32_NORM_VERDICTS", {})
    monkeypatch.setattr(vrn, "_fp32_norm_probe", lambda t: pytest.fail("a reference forward must not probe"))
    x = torch.randn(1, 96, 2, 5, 7).to(torch.bfloat16)
    direct = torch.linalg.vector_norm(x, dim=1, keepdim=True, dtype=torch.float32)
    assert torch.equal(vrn.fp32_channel_norm(x).view(torch.int32), direct.view(torch.int32))

    # The model's own forward (e.g. QwenImage21RMS_norm) calls the shared helper without the fast path.
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm

    norm = WanRMS_norm(96, images=False).eval().to(x.dtype)
    with torch.no_grad():
        norm.gamma.uniform_(0.5, 1.5)
        reference = vrn.rms_norm_fastpath(norm, x)
        expected = (x.float() / direct.clamp_min(1e-12)).to(x.dtype) * norm.scale * norm.gamma + norm.bias
    assert reference is not None
    torch.testing.assert_close(reference, expected, rtol=0, atol=0)  # the reduction it always read
    assert not vrn._FP32_NORM_VERDICTS  # nothing probed on the reference path


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_probes_never_run_on_an_assembled_tensor(name: str, monkeypatch) -> None:
    """Every first-use probe during a decode runs on a ``meta`` template, so a declined probe frees nothing.

    This is the invariant behind "a declined probe never needs more memory than ``off``": if no probe ever sees a
    real assembled input, no fallback can be reached while that input is alive.
    """
    monkeypatch.setattr(fp, "_kernels_allowed", lambda x: not torch.is_grad_enabled())
    reference, candidate = _build_pair(name, torch.float32)
    assert install_wan_vae_fastpath(candidate, level="lossless").installed
    probed_devices = []
    original = fp._equal_on_random_operands

    def recording(x, weight, *args, **kwargs):
        probed_devices.append(x.device.type)
        return original(x, weight, *args, **kwargs)

    monkeypatch.setattr(fp, "_equal_on_random_operands", recording)
    _, channels, compression, latent_frames = BUILDERS[name]
    latents = torch.randn(1, 4, latent_frames, 6, 8)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    assert probed_devices, "the decode should have probed at least one shape"
    assert set(probed_devices) == {"meta"}, f"a probe ran on a real tensor: {sorted(set(probed_devices))}"
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_decode_reads_the_norm_reduction_its_reference_reads(name: str, monkeypatch) -> None:
    """A ``lossless`` decode must ask for its family's reference reduction, or it is not bitwise ``off``.

    diffusers' norms normalize an fp32 copy, so their fast path probes and prefers that; Qwen-Image-2.1's norm
    calls ``vae_rms_norm`` itself, so ``off`` reads the low-precision tensor and the fast path must too. Backends
    where the two reductions agree cannot see the difference, hence this checks the request, not the values.
    """
    from vllm_omni.diffusion.layers import vae_rms_norm as vrn

    family = next(f for f in fam.families() if f.name == name)
    original = vrn.fp32_channel_norm
    asked: list[bool] = []

    def recording(x, *, probe=False):
        asked.append(probe)
        return original(x, probe=probe)

    monkeypatch.setattr(vrn, "fp32_channel_norm", recording)
    monkeypatch.setattr(fp, "_kernels_allowed", lambda x: not torch.is_grad_enabled())
    reference, candidate = _build_pair(name, torch.float32)
    assert install_wan_vae_fastpath(candidate, level="lossless").installed
    _, _, _, latent_frames = BUILDERS[name]
    latents = torch.randn(1, 4, latent_frames, 6, 8)
    with torch.no_grad():
        expected = reference.decode(latents, return_dict=False)[0]
        actual = candidate.decode(latents, return_dict=False)[0]
    if family.rms_norm is None:
        assert not asked, f"{name} keeps its own RMS norm forward, so the fast path must not take this path"
    else:
        assert set(asked) == {family.rms_norm_upcasts}, (
            f"{name}: decode asked for probe={sorted(set(asked))}, its reference needs {family.rms_norm_upcasts}"
        )
    assert torch.equal(actual, expected)


def _install_as_xpu(monkeypatch, vae: nn.Module, level: str = "channels_last"):
    """Install as on XPU: the installer's platform check passes, the oneDNN conv+add post-op stays a CPU op."""
    monkeypatch.setattr(install_module, "_is_xpu", lambda device: True)
    return install_wan_vae_fastpath(vae, level=level)


def _decoder_tail(decoder: nn.Module) -> set[nn.Module]:
    return {*decoder.up_blocks[-1].modules(), *decoder.norm_out.modules(), *decoder.conv_out.modules()}


def test_xpu_channels_last_keeps_the_last_up_block_and_head_channels_first(monkeypatch) -> None:
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    decoder = candidate.decoder
    _install_as_xpu(monkeypatch, candidate)
    tail = _decoder_tail(decoder)
    for module in decoder.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d)) and module.weight.shape[-1] > 1:
            channels_last = not module.weight.is_contiguous()
            assert channels_last == (module not in tail), module
        cfg = getattr(module, fp.CFG_ATTR, None)
        if cfg is not None and module is not decoder:
            assert cfg.channels_last, module
            assert cfg.channels_last_activations == (module not in tail), module
            assert cfg.fuse_conv_residual
    assert getattr(decoder, fp.CFG_ATTR).channels_first_tail


@pytest.mark.parametrize("name", ["qwen_image", "qwen_image_21"])
def test_channels_first_tail_is_xpu_and_family_specific(monkeypatch, name: str) -> None:
    _, candidate = _build_pair(name, torch.float32)
    install_wan_vae_fastpath(candidate, level="channels_last")
    cpu_cfg = getattr(candidate.decoder, fp.CFG_ATTR)
    assert not cpu_cfg.channels_first_tail and not cpu_cfg.fuse_conv_residual, "XPU-only decoder tuning on CPU"
    uninstall_wan_vae_fastpath(candidate)
    _install_as_xpu(monkeypatch, candidate)
    cfg = getattr(candidate.decoder, fp.CFG_ATTR)
    assert cfg.channels_first_tail == find_family(candidate).xpu_channels_first_tail == (name == "qwen_image_21")


def test_xpu_channels_last_is_lossless_and_encoder_neutral(monkeypatch) -> None:
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    _install_as_xpu(monkeypatch, candidate, level="lossless")
    install_wan_vae_encoder_fastpath(candidate, level="channels_last")
    for module in candidate.modules():
        cfg = getattr(module, fp.CFG_ATTR, None)
        if cfg is not None:
            assert not cfg.channels_first_tail and not cfg.fuse_conv_residual, module


def test_xpu_channels_last_uninstall_restores_forwards_and_layouts(monkeypatch) -> None:
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    strides = {name: p.stride() for name, p in candidate.decoder.named_parameters()}
    _install_as_xpu(monkeypatch, candidate)
    uninstall_wan_vae_fastpath(candidate)
    assert REPORT_ATTR not in candidate.__dict__
    for module in candidate.decoder.modules():
        assert "forward" not in module.__dict__ and fp.CFG_ATTR not in module.__dict__, module
    assert {name: p.stride() for name, p in candidate.decoder.named_parameters()} == strides


def test_xpu_channels_last_decode_is_close(monkeypatch, kernel_paths: bool) -> None:
    reference, candidate = _build_pair("qwen_image_21", torch.float32)
    _install_as_xpu(monkeypatch, candidate)
    fused = []
    conv_add_residual = fp._conv_add_residual

    def spy(*args):
        out = conv_add_residual(*args)
        fused.append(out is not None)
        return out

    monkeypatch.setattr(fp, "_conv_add_residual", spy)
    torch.manual_seed(1)
    latents = torch.randn(1, 4, 1, 6, 8)
    with torch.no_grad():
        torch.testing.assert_close(
            candidate.decode(latents, return_dict=False)[0],
            reference.decode(latents, return_dict=False)[0],
            atol=1e-4,
            rtol=1e-4,
        )
    assert fused, "residual blocks did not reach the conv + residual fusion"
    if kernel_paths and fp._onednn_conv_add_available(torch.device("cpu"), torch.float32):
        assert all(fused), fused
    elif not kernel_paths:
        assert not any(fused), "fused without kernel paths"


def _batch_stride(t: torch.Tensor, stride: int) -> torch.Tensor:
    """``t`` (batch 1) with a different, irrelevant batch stride, as attention outputs can have."""
    return t.as_strided(t.shape, (stride, *t.stride()[1:]), t.storage_offset())


@pytest.mark.parametrize("memory_format", [torch.contiguous_format, torch.channels_last_3d])
@pytest.mark.parametrize("odd_batch_stride", [False, True])
def test_conv_add_residual_matches_conv_plus_residual(monkeypatch, memory_format, odd_batch_stride) -> None:
    if not fp._onednn_conv_add_available(torch.device("cpu"), torch.float32):
        pytest.skip("oneDNN convolution + add post-op unavailable in this torch build")
    monkeypatch.setattr(fp, "_kernels_allowed", lambda x: not torch.is_grad_enabled())
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    _install_as_xpu(monkeypatch, candidate)
    channels_last = memory_format == torch.channels_last_3d
    block = next(
        module
        for module in candidate.decoder.modules()
        if type(module).__name__ == "QwenImage21ResidualBlock"
        and getattr(module.conv2, fp.CFG_ATTR).channels_last_activations == channels_last
    )
    conv = block.conv2
    torch.manual_seed(2)
    x = torch.randn(1, conv.in_channels, 1, 6, 8).contiguous(memory_format=memory_format)
    residual = torch.randn(1, conv.out_channels, 1, 6, 8).contiguous(memory_format=memory_format)
    if odd_batch_stride:
        residual = _batch_stride(residual, conv.out_channels)
    other_format = torch.contiguous_format if channels_last else torch.channels_last_3d
    with torch.no_grad():
        expected = conv(x) + residual
        fused = fp._conv_add_residual(conv, x, residual, None)
        assert fused is not None
        torch.testing.assert_close(fused, expected, atol=1e-5, rtol=1e-5)
        assert fp._conv_add_residual(conv, x, residual.contiguous(memory_format=other_format), None) is None
        assert fp._conv_add_residual(conv, x, residual, torch.zeros(conv.out_channels)) is None
    assert fp._conv_add_residual(conv, x, residual, None) is None, "declines under autograd"


def _residual_block_conv(candidate: nn.Module) -> nn.Module:
    return next(m.conv2 for m in candidate.decoder.modules() if type(m).__name__ == "QwenImage21ResidualBlock")


def test_conv_add_probe_rejects_a_wrong_post_op(monkeypatch) -> None:
    monkeypatch.setattr(fp, "_CONV_ADD_OK", {})
    monkeypatch.setattr(
        fp, "_conv_add_op", lambda: lambda x, other, w, b, *args: nn.functional.conv2d(x, w, b, padding=1)
    )
    assert not fp._onednn_conv_add_available(torch.device("cpu"), torch.float32)
    assert fp._CONV_ADD_OK == {(torch.device("cpu"), torch.float32): False}


@pytest.mark.parametrize("error", [RuntimeError, torch.OutOfMemoryError])
def test_conv_add_op_error_declines_or_propagates(monkeypatch, error) -> None:
    monkeypatch.setattr(fp, "_kernels_allowed", lambda x: not torch.is_grad_enabled())
    _, candidate = _build_pair("qwen_image_21", torch.float32)
    _install_as_xpu(monkeypatch, candidate)
    conv = _residual_block_conv(candidate)
    memory_format = torch.channels_last_3d if getattr(conv, fp.CFG_ATTR).channels_last_activations else None
    x = torch.randn(1, conv.in_channels, 1, 6, 8)
    residual = torch.randn(1, conv.out_channels, 1, 6, 8)
    if memory_format is not None:
        x, residual = x.contiguous(memory_format=memory_format), residual.contiguous(memory_format=memory_format)
    key = (x.device, x.dtype)
    monkeypatch.setattr(fp, "_CONV_ADD_OK", {key: True})

    def failing_op():
        def op(*args):
            raise error("simulated oneDNN failure")

        return op

    monkeypatch.setattr(fp, "_conv_add_op", failing_op)
    with torch.no_grad():
        if error is torch.OutOfMemoryError:
            with pytest.raises(torch.OutOfMemoryError):
                fp._conv_add_residual(conv, x, residual, None)
            assert fp._CONV_ADD_OK[key], "an out-of-memory error must not disable the fusion"
        else:
            assert fp._conv_add_residual(conv, x, residual, None) is None
            assert not fp._CONV_ADD_OK[key]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends import flash_attn, flash_attn_hub
from vllm_omni.diffusion.attention.backends.abstract import AttentionBackend, AttentionMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.attention.backends.flash_attn_hub import (
    FlashAttention3HubBackend,
    FlashAttention3HubImpl,
    FlashAttentionHubBackend,
    FlashAttentionHubImpl,
)
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.platforms import current_omni_platform


def _clear_hub_module_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.attention.backends import flash_attn_hub

    monkeypatch.setattr(flash_attn_hub, "_hub_modules", {})


@pytest.mark.core_model
@pytest.mark.cpu
def test_flash_attention_hub_uses_torch_stable_abi_build(monkeypatch):
    """Torch 2.14 has no FA2 v1/v2 binaries; v3 supplies a stable-ABI build."""
    from vllm_omni.diffusion.attention.backends.flash_attn_hub import _load_hub_module

    kernel = types.SimpleNamespace(flash_attn_func=lambda *args, **kwargs: None)
    attempted = []

    def get_kernel(repo_id, *, version):
        attempted.append(version)
        if version in (1, 2):
            raise FileNotFoundError("Torch version 2.13 does not match environment Torch version 2.14")
        assert version == 3
        return kernel

    monkeypatch.setitem(sys.modules, "kernels", types.SimpleNamespace(get_kernel=get_kernel))
    assert _load_hub_module("kernels-community/flash-attn2") is kernel
    assert 3 in attempted


@pytest.mark.core_model
@pytest.mark.cpu
def test_explicit_kernels_hub_selection_does_not_fallback(monkeypatch: pytest.MonkeyPatch):
    # Explicit FA/Sage selections must not initialize the unrelated cuDNN runtime.
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: pytest.fail("Unexpected cuDNN initialization"))

    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    # Temporarily hide/remove kernels module if present
    monkeypatch.setitem(sys.modules, "kernels", None)

    # Use monkeypatch to mock CudaOmniPlatform capability and package checker to allow FLASH_ATTN
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(8, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": True})

    with pytest.raises(ImportError, match="explicitly selected"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_HUB", head_size=64)
    with pytest.raises(ImportError, match="explicitly selected"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_3_HUB", head_size=64)

    kernels_module = types.ModuleType("kernels")
    monkeypatch.setitem(sys.modules, "kernels", kernels_module)
    with pytest.raises(ValueError, match="require.*Hopper GPU"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_3_HUB", head_size=64)

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(10, 3)),
    )
    with pytest.raises(ValueError, match="current FA2 kernels require"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_HUB", head_size=64)
    with pytest.raises(ValueError, match="require.*Hopper GPU"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_3_HUB", head_size=64)


@pytest.mark.core_model
@pytest.mark.cpu
def test_explicit_kernels_hub_variant_miss_does_not_fallback(monkeypatch: pytest.MonkeyPatch):
    """Explicit Hub backends must fail loudly when no build variant resolves (#6971)."""
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(9, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": True})
    _clear_hub_module_cache(monkeypatch)

    kernels_module = types.ModuleType("kernels")

    def _missing_variant(repo_id, version=None, **kwargs):
        raise FileNotFoundError(f"Cannot find a build variant for this system in {repo_id}")

    kernels_module.get_kernel = _missing_variant  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kernels", kernels_module)

    with pytest.raises(RuntimeError, match="no compatible build"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_3_HUB", head_size=64)
    with pytest.raises(RuntimeError, match="no compatible build"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_HUB", head_size=64)


@pytest.mark.core_model
@pytest.mark.cpu
def test_explicit_kernels_hub_preflight_uses_v2_when_v1_misses(monkeypatch: pytest.MonkeyPatch):
    """Preflight must share _load_hub_module's (1, 2) policy, not pin version=1."""
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(9, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": True})
    _clear_hub_module_cache(monkeypatch)

    kernels_module = types.ModuleType("kernels")
    versions_tried: list[int | None] = []

    def _v1_miss_v2_hit(repo_id, version=None, **kwargs):
        versions_tried.append(version)
        if version == 1:
            raise FileNotFoundError(f"Cannot find a build variant for this system in {repo_id}")
        return types.SimpleNamespace(name=f"{repo_id}@v{version}")

    kernels_module.get_kernel = _v1_miss_v2_hit  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kernels", kernels_module)

    fa3_path = CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_3_HUB", head_size=64)
    assert fa3_path == DiffusionAttentionBackendEnum.FLASH_ATTN_3_HUB.get_path()
    fa2_path = CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN_HUB", head_size=64)
    assert fa2_path == DiffusionAttentionBackendEnum.FLASH_ATTN_HUB.get_path()
    assert versions_tried == [1, 2, 1, 2]


@pytest.mark.core_model
@pytest.mark.cpu
def test_explicit_flash_attention_unavailable_does_not_fallback(monkeypatch: pytest.MonkeyPatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(8, 0)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": False})

    with pytest.raises(ValueError, match="explicitly selected but is unsupported"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN", head_size=64)

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(10, 3)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": True})
    monkeypatch.setattr(CudaOmniPlatform, "has_flash_attn_4", classmethod(lambda cls: False))
    with pytest.raises(ValueError, match="requires CuTe FlashAttention-4"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("FLASH_ATTN", head_size=64)


@pytest.mark.core_model
@pytest.mark.cpu
def test_explicit_sage_attention_unsupported_arch_does_not_reach_kernel(monkeypatch: pytest.MonkeyPatch):
    from vllm.platforms.interface import DeviceCapability

    from vllm_omni.diffusion.envs import PACKAGES_CHECKER
    from vllm_omni.platforms.cuda.platform import CudaOmniPlatform

    monkeypatch.setattr(
        CudaOmniPlatform,
        "get_device_capability",
        classmethod(lambda cls, device_id=0: DeviceCapability(10, 3)),
    )
    monkeypatch.setattr(PACKAGES_CHECKER, "get_packages_info", lambda: {"has_flash_attn": False})

    with pytest.raises(ValueError, match="does not provide a kernel for sm_103"):
        CudaOmniPlatform.get_diffusion_attn_backend_cls("SAGE_ATTN", head_size=64)


@pytest.mark.nvidia_only
@pytest.mark.core_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_kernels_hub_execution():
    """Verify basic forward of flash_attn_hub and flash_attn_3_hub, comparing with SDPA reference."""
    device = torch.device(current_omni_platform.device_type)
    dtype = torch.bfloat16

    num_heads = 8
    head_dim = 64
    seq_len = 32
    batch_size = 1

    torch.manual_seed(42)
    q = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    k = q.clone()
    v = q.clone()

    # 1. Test PyTorch SDPA reference
    sdpa_impl = SDPAImpl(num_heads=num_heads, head_size=head_dim, softmax_scale=1.0 / (head_dim**0.5), causal=False)
    attn_metadata_sdpa = AttentionMetadata(attn_mask=None)
    output_ref = sdpa_impl.forward(q.clone(), k.clone(), v.clone(), attn_metadata_sdpa)

    # 2. Test FlashAttentionHubBackend (FlashAttention 2)
    from vllm_omni.diffusion.attention.backends.flash_attn_hub import FlashAttentionHubImpl

    fa_hub_impl = FlashAttentionHubImpl(
        num_heads=num_heads, head_size=head_dim, softmax_scale=1.0 / (head_dim**0.5), causal=False
    )
    output_fa_hub = fa_hub_impl.forward(q.clone(), k.clone(), v.clone(), attn_metadata_sdpa)
    assert output_fa_hub.shape == q.shape
    assert not torch.isnan(output_fa_hub).any()
    max_diff = torch.max(torch.abs(output_ref - output_fa_hub)).item()
    assert max_diff < 1e-2, f"FlashAttentionHub output differs too much from SDPA reference: {max_diff}"

    # 3. Test FlashAttention3HubBackend (FlashAttention 3, Hopper+ only)
    major, _minor = torch.cuda.get_device_capability()
    if major < 9:
        pytest.skip("FLASH_ATTN_3_HUB execution requires Hopper-class GPU (compute capability >= 9.0)")

    from vllm_omni.diffusion.attention.backends.flash_attn_hub import FlashAttention3HubImpl

    fa3_hub_impl = FlashAttention3HubImpl(
        num_heads=num_heads, head_size=head_dim, softmax_scale=1.0 / (head_dim**0.5), causal=False
    )
    output_fa3_hub = fa3_hub_impl.forward(q.clone(), k.clone(), v.clone(), attn_metadata_sdpa)
    assert output_fa3_hub.shape == q.shape
    assert not torch.isnan(output_fa3_hub).any()
    max_diff = torch.max(torch.abs(output_ref - output_fa3_hub)).item()
    assert max_diff < 1e-2, f"FlashAttention3Hub output differs too much from SDPA reference: {max_diff}"


class _HostReadCounter(TorchDispatchMode):
    """Count tensor-to-Python reads that synchronize device and host."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.is_nonzero.default, torch.ops.aten._local_scalar_dense.default):
            self.count += 1
        return func(*args, **(kwargs or {}))


class _FakePlatform:
    def __init__(self, platform: str) -> None:
        self._platform = platform

    def is_cuda(self) -> bool:
        return self._platform == "cuda"

    def is_rocm(self) -> bool:
        return self._platform == "rocm"

    def is_musa(self) -> bool:
        return self._platform == "musa"


class _StubHubModule:
    def __init__(self, calls: list[str]) -> None:
        self._calls = calls

    def flash_attn_func(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        del k, v, kwargs
        self._calls.append("dense")
        return q

    def flash_attn_varlen_func(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        del k, v, kwargs
        self._calls.append("varlen")
        return q


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        ("cuda", True),
        ("rocm", True),
        ("musa", True),
        ("xpu", False),
        ("npu", False),
        ("cpu", False),
    ],
)
def test_supports_published_mask_mode_by_platform(monkeypatch: pytest.MonkeyPatch, platform: str, expected: bool):
    fake = _FakePlatform(platform)
    monkeypatch.setattr(flash_attn, "current_omni_platform", fake)
    monkeypatch.setattr(flash_attn_hub, "current_omni_platform", fake)

    assert AttentionBackend.supports_published_mask_mode() is False
    assert SDPABackend.supports_published_mask_mode() is False
    assert FlashAttentionBackend.supports_published_mask_mode() is expected
    assert FlashAttentionHubBackend.supports_published_mask_mode() is expected
    assert FlashAttention3HubBackend.supports_published_mask_mode() is expected


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("impl_cls", "repo_id"),
    [
        (FlashAttentionHubImpl, "kernels-community/flash-attn2"),
        (FlashAttention3HubImpl, "kernels-community/flash-attn3"),
    ],
)
@pytest.mark.parametrize(
    ("mask_mode", "all_valid", "expected_path", "expected_host_reads"),
    [
        (None, True, "dense", 1),
        (None, False, "masked", 1),
        ("none", True, "dense", 0),
        ("none", False, "dense", 0),
        ("padding", True, "masked", 0),
        ("padding", False, "masked", 0),
        ("arbitrary", False, "masked", 0),
    ],
)
def test_hub_forward_cuda_honors_attention_mask_mode(
    monkeypatch: pytest.MonkeyPatch,
    impl_cls: type[FlashAttentionHubImpl] | type[FlashAttention3HubImpl],
    repo_id: str,
    mask_mode: str | None,
    all_valid: bool,
    expected_path: str,
    expected_host_reads: int,
):
    calls: list[str] = []
    monkeypatch.setattr(
        flash_attn_hub, "_get_hub_module", lambda rid: _StubHubModule(calls) if rid == repo_id else None
    )

    impl = impl_cls(num_heads=4, head_size=64, softmax_scale=0.125, causal=False)

    def _stub_masked(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        del k, v, mask
        calls.append("masked")
        return q

    monkeypatch.setattr(impl, "_forward_varlen_masked", _stub_masked)

    query = torch.randn(2, 8, 4, 64)
    mask = torch.ones((2, 8), dtype=torch.bool)
    if not all_valid:
        mask[1, 5:] = False
    extra = {} if mask_mode is None else {"attention_mask_mode": mask_mode}
    metadata = AttentionMetadata(attn_mask=mask, extra=extra)

    with _HostReadCounter() as counter:
        out = impl.forward_cuda(query, query, query, metadata)

    assert out.shape == query.shape
    assert calls == [expected_path]
    assert counter.count == expected_host_reads


@pytest.mark.core_model
@pytest.mark.cpu
@pytest.mark.parametrize(
    ("impl_cls", "repo_id"),
    [
        (FlashAttentionHubImpl, "kernels-community/flash-attn2"),
        (FlashAttention3HubImpl, "kernels-community/flash-attn3"),
    ],
)
@pytest.mark.parametrize("bad_mode", ["invalid", "unknown"])
def test_hub_forward_cuda_rejects_invalid_attention_mask_mode(
    monkeypatch: pytest.MonkeyPatch,
    impl_cls: type[FlashAttentionHubImpl] | type[FlashAttention3HubImpl],
    repo_id: str,
    bad_mode: str,
):
    calls: list[str] = []
    monkeypatch.setattr(
        flash_attn_hub, "_get_hub_module", lambda rid: _StubHubModule(calls) if rid == repo_id else None
    )
    impl = impl_cls(num_heads=4, head_size=64, softmax_scale=0.125, causal=False)
    query = torch.randn(1, 4, 4, 64)
    metadata = AttentionMetadata(
        attn_mask=torch.ones((1, 4), dtype=torch.bool),
        extra={"attention_mask_mode": bad_mode},
    )

    with pytest.raises(ValueError, match="attention_mask_mode"):
        impl.forward_cuda(query, query, query, metadata)


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_kernels_hub_mask_mode_cuda():
    """Verify Hub mask_mode dispatch and host-read elimination on real CUDA kernels."""
    device = torch.device(current_omni_platform.device_type)
    dtype = torch.bfloat16
    num_heads, head_dim, seq_len, batch_size = 8, 64, 32, 2

    torch.manual_seed(7)
    q = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    k = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
    v = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)

    full_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
    padded_mask = full_mask.clone()
    padded_mask[1, 20:] = False

    sdpa_impl = SDPAImpl(num_heads=num_heads, head_size=head_dim, softmax_scale=1.0 / (head_dim**0.5), causal=False)
    ref_full = sdpa_impl.forward(q, k, v, AttentionMetadata(attn_mask=None))
    ref_padded = sdpa_impl.forward(q, k, v, AttentionMetadata(attn_mask=padded_mask))

    impls: list[FlashAttentionHubImpl | FlashAttention3HubImpl] = [
        FlashAttentionHubImpl(
            num_heads=num_heads, head_size=head_dim, softmax_scale=1.0 / (head_dim**0.5), causal=False
        )
    ]
    major, _minor = torch.cuda.get_device_capability()
    if major >= 9:
        impls.append(
            FlashAttention3HubImpl(
                num_heads=num_heads, head_size=head_dim, softmax_scale=1.0 / (head_dim**0.5), causal=False
            )
        )

    for impl in impls:
        with _HostReadCounter() as unpublished_full_reads:
            out_unpublished_full = impl.forward(q, k, v, AttentionMetadata(attn_mask=full_mask))
        with _HostReadCounter() as none_reads:
            out_none = impl.forward(
                q, k, v, AttentionMetadata(attn_mask=full_mask, extra={"attention_mask_mode": "none"})
            )
        assert unpublished_full_reads.count == 1
        assert none_reads.count == 0
        assert torch.max(torch.abs(out_none - ref_full)).item() < 1e-2
        assert torch.max(torch.abs(out_unpublished_full - out_none)).item() < 1e-2

        with _HostReadCounter() as unpublished_padded_reads:
            out_unpublished_padded = impl.forward(q, k, v, AttentionMetadata(attn_mask=padded_mask))
        with _HostReadCounter() as published_padded_reads:
            out_published_padded = impl.forward(
                q, k, v, AttentionMetadata(attn_mask=padded_mask, extra={"attention_mask_mode": "padding"})
            )
        assert published_padded_reads.count == unpublished_padded_reads.count - 1
        assert torch.equal(out_published_padded, out_unpublished_padded)
        assert torch.max(torch.abs(out_published_padded[0] - ref_padded[0])).item() < 1e-2
        assert torch.max(torch.abs(out_published_padded[1, :20] - ref_padded[1, :20])).item() < 1e-2

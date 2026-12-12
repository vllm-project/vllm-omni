# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch import nn

from tests.diffusion.attention.sla_reference import video_mask_reference
from vllm_omni.diffusion.attention.backends import sla_attn
from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionMetadata,
    PackedPaddingMetadata,
    VideoTokenLayout,
    VideoTokenSpan,
)
from vllm_omni.diffusion.attention.backends.sla_attention.block_map import _prefix_block_mask, protected_block_mask
from vllm_omni.diffusion.attention.backends.sla_attention.config import SLASpec
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class RecordingSLA(nn.Module):
    """CPU provider double: records layout and exercises a learned projection."""

    def __init__(self, head_dim, **options):
        super().__init__()
        self.options = options
        self.proj_l = nn.Linear(head_dim, head_dim, dtype=torch.float32)
        nn.init.zeros_(self.proj_l.weight)
        nn.init.zeros_(self.proj_l.bias)
        self.calls = []

    def forward(self, q, k, v):
        self.calls.append((q, k, v))
        return v + self.proj_l(v.float()).to(v.dtype)


@pytest.fixture
def impl(monkeypatch):
    monkeypatch.setattr(sla_attn, "_mindiesd_sla_cls", lambda: RecordingSLA)
    return make_impl()


def make_impl(*, head_size=64, **updates):
    options = dict(
        num_heads=2,
        head_size=head_size,
        softmax_scale=head_size**-0.5,
        qkv_layout="BSND",
        prefix="blocks.0.attn",
        role="minimax_h3.dit",
        backend_kwargs={"sla": {"topk": 1.0}},
    )
    return sla_attn.SLAAttentionImpl(**(options | updates))


def metadata(used=5):
    cu = torch.tensor([0, used], dtype=torch.int32)
    return AttentionMetadata(packed_padding=PackedPaddingMetadata(used, used, cu, cu))


def test_supported_head_sizes():
    assert sla_attn.SLAAttentionBackend.get_supported_head_sizes() == [64, 128]


@pytest.mark.parametrize("head_size", [16, 32])
@pytest.mark.parametrize("precision", ["bf16", "fp8"])
@pytest.mark.parametrize("protect_prefix_kv", [False, True])
def test_unsupported_head_size_rejected_before_provider(monkeypatch, head_size, precision, protect_prefix_kv):
    monkeypatch.setattr(sla_attn, "_mindiesd_sla_cls", lambda: pytest.fail("Unexpected MindIE-SD provider lookup"))
    options = {"precision": precision, "protect_prefix_kv": protect_prefix_kv}
    with pytest.raises(ValueError, match=rf"head_size={head_size}.*64.*128"):
        make_impl(head_size=head_size, backend_kwargs={"sla": options})


@pytest.mark.parametrize("head_size", [64, 128])
def test_layout_padding_and_projection(monkeypatch, head_size):
    monkeypatch.setattr(sla_attn, "_mindiesd_sla_cls", lambda: RecordingSLA)
    impl = make_impl(head_size=head_size)
    q = torch.randn(1, 8, 2, head_size, dtype=torch.bfloat16)
    out = impl.forward_npu(q, q, q, metadata())
    call = impl.sla_module.calls[-1]
    assert call[0].shape == (1, 2, 5, head_size)
    assert all(x.is_contiguous() for x in call)
    torch.testing.assert_close(out[:, :5], q[:, :5])
    assert torch.count_nonzero(out[:, 5:]) == 0
    with torch.no_grad():
        impl.sla_module.proj_l.bias.fill_(1)
    changed = impl.forward_npu(q, q, q, metadata())
    torch.testing.assert_close(changed[:, :5], q[:, :5] + 1)
    assert torch.count_nonzero(changed[:, 5:]) == 0
    assert impl.sla_module.options["topk"] == 1.0


@pytest.mark.parametrize("used", [64, 192, 1216])
def test_zero_selected_blocks_rejected_before_provider(impl, used):
    short = make_impl(backend_kwargs={"sla": {"topk": 0.05}})
    q = torch.zeros(1, used, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="zero KV blocks"):
        short.forward_npu(q, q, q, metadata(used))
    assert not short.sla_module.calls


@pytest.mark.parametrize("topk", [0, -0.1, 1.1, float("nan"), float("inf"), True, "0.05"])
def test_invalid_topk(topk):
    with pytest.raises(ValueError, match="sla.topk"):
        SLASpec(topk=topk)


@pytest.mark.parametrize(
    "options",
    [
        {"blkq": 32},
        {"blkk": True},
        {"feature_map": "unknown"},
        {"zero_init": "false"},
        {"precision": "fp4"},
        {"protect_prefix_kv": "true"},
    ],
)
def test_invalid_sla_options(options):
    with pytest.raises(ValueError, match="sla."):
        SLASpec(**options)


def test_attention_spec():
    assert AttentionSpec("SLA_ATTN").backend_kwargs() == {"sla": vars(SLASpec())}
    assert AttentionSpec("SLA_ATTN", sla={"topk": 0.1, "zero_init": True}).sla.zero_init is True
    with pytest.raises(ValueError, match="SLA_ATTN"):
        AttentionSpec("FLASH_ATTN", sla={"topk": 0.05})


@pytest.mark.parametrize("non_video_blocks", [2, 4])
def test_prefix_block_mask_keeps_prefix_and_selects_from_video(non_video_blocks):
    scores = torch.tensor([[[[100.0, -20.0, 0.0, 2.0], [60.0, -5.0, 5.0, -1.0]]]])
    mask, kept = _prefix_block_mask(scores, non_video_blocks, 0.05)
    expected = [[1, 1, 0, 1], [1, 1, 1, 0]] if non_video_blocks == 2 else [[1] * 4] * 2
    assert mask.dtype == torch.int8
    assert mask[0, 0].tolist() == expected
    assert kept == (1 if non_video_blocks == 2 else 0)


@pytest.mark.parametrize(
    "layout",
    [
        VideoTokenLayout(prefix_len=65, latent_grid=(1, 1, 194)),
        VideoTokenLayout(used_len=259, video_spans=(VideoTokenSpan(65, (1, 1, 194), "target"),)),
    ],
)
def test_prefix_boundary_uses_valid_packed_layout(layout):
    assert sla_attn._video_tail_start(layout, 259) == 65
    with pytest.raises(ValueError, match="SLA prefix protection"):
        sla_attn._video_tail_start(layout, 320)


def test_prefix_boundary_rejects_reference_spans():
    layout = VideoTokenLayout(
        used_len=259,
        video_spans=(VideoTokenSpan(32, (1, 1, 16), "reference"), VideoTokenSpan(65, (1, 1, 194), "target")),
    )
    with pytest.raises(ValueError, match="one target video tail"):
        sla_attn._video_tail_start(layout, 259)


@pytest.mark.parametrize("config_role", ["self", "minimax_h3.dit"])
def test_per_role_config_keeps_refiner_dense(config_role):
    config = AttentionConfig(
        default={"backend": "FLASH_ATTN"},
        per_role={
            config_role: {"backend": "SLA_ATTN", "sla": {"topk": 0.05, "zero_init": True}},
            "minimax_h3.token_refiner": {"backend": "FLASH_ATTN"},
        },
    )
    assert config.resolve_with_source("minimax_h3.dit", "self")[0].sla.zero_init
    assert config.resolve_with_source("minimax_h3.token_refiner", "self")[0].backend == "FLASH_ATTN"


def test_missing_provider_is_actionable(monkeypatch):
    import sys
    from types import ModuleType

    monkeypatch.setitem(sys.modules, "mindiesd", ModuleType("mindiesd"))
    monkeypatch.setitem(sys.modules, "mindiesd.layers", ModuleType("mindiesd.layers"))
    with pytest.raises(ImportError, match="requires MindIE-SD"):
        sla_attn.SLAAttentionBackend.validate_available()


@pytest.fixture
def mindiesd_helpers(monkeypatch):
    import sys
    from types import ModuleType

    ops = ModuleType("mindiesd.layers._custom_ops")
    triton = ModuleType("mindiesd.layers.flash_attn.sparse_linear_attn_triton")
    platform = ModuleType("mindiesd.utils.get_platform")
    monkeypatch.setattr(ops, "block_sparse_attention", lambda **kwargs: None, raising=False)
    monkeypatch.setattr(triton, "get_block_map", lambda *args: None, raising=False)
    monkeypatch.setattr(triton, "mean_pool", lambda *args: None, raising=False)
    monkeypatch.setattr(platform, "is_a5_device", lambda: True, raising=False)
    for module in (ops, triton, platform):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sla_attn, "_mindiesd_sla_cls", lambda: RecordingSLA)
    return {
        export: module
        for module, export in (
            (ops, "block_sparse_attention"),
            (triton, "get_block_map"),
            (triton, "mean_pool"),
            (platform, "is_a5_device"),
        )
    }


@pytest.mark.parametrize("precision,path", [("bf16", "BF16 SLA prefix protection"), ("fp8", "FP8 SLA")])
@pytest.mark.parametrize("export", ["block_sparse_attention", "get_block_map"])
def test_missing_sparse_helper_reports_sla_path(monkeypatch, mindiesd_helpers, precision, path, export):
    module = mindiesd_helpers[export]
    monkeypatch.delattr(module, export)
    with pytest.raises(ImportError, match=path) as error:
        make_impl(backend_kwargs={"sla": {"precision": precision, "protect_prefix_kv": precision == "bf16"}})
    assert f"{module.__name__}.{export}" in str(error.value)
    assert isinstance(error.value.__cause__, ImportError)


def test_missing_a5_probe_reports_bf16_prefix_path(monkeypatch, mindiesd_helpers):
    monkeypatch.delattr(mindiesd_helpers["is_a5_device"], "is_a5_device")
    with pytest.raises(ImportError, match="BF16 SLA prefix protection.*is_a5_device"):
        make_impl(backend_kwargs={"sla": {"protect_prefix_kv": True}})


def test_protected_block_mask_matches_video_reference(monkeypatch, mindiesd_helpers):
    def mean_pool(x, block):
        return torch.stack([part.mean(dim=-2) for part in x.split(block, dim=-2)], dim=-2)

    monkeypatch.setattr(mindiesd_helpers["mean_pool"], "mean_pool", mean_pool)
    rng = torch.Generator().manual_seed(42)
    q, k = (torch.randn(1, 2, 383, 64, generator=rng) for _ in range(2))
    mask = protected_block_mask(q, k, topk=0.5, blkq=128, blkk=64, prefix_tokens=65)
    expected = video_mask_reference(q, k, blkq=128, blkk=64, prefix_blocks=2, keep=2)
    assert torch.all(mask[..., :2] == 1)
    torch.testing.assert_close(mask[..., 2:], expected, atol=0, rtol=0)


def test_missing_mean_pool_reports_prefix_path(monkeypatch, mindiesd_helpers):
    monkeypatch.delattr(mindiesd_helpers["mean_pool"], "mean_pool")
    q = torch.zeros(1, 1, 64, 64, dtype=torch.bfloat16)
    with pytest.raises(ImportError, match="SLA prefix KV protection.*mean_pool"):
        protected_block_mask(q, q, topk=0.5, blkq=64, blkk=64, prefix_tokens=32)


@pytest.mark.parametrize("op", [lambda **kwargs: None, object()], ids=["missing-scale", "uninspectable"])
def test_incompatible_fp8_operator_reports_required_signature(monkeypatch, mindiesd_helpers, op):
    monkeypatch.setattr(mindiesd_helpers["block_sparse_attention"], "block_sparse_attention", op)
    with pytest.raises(RuntimeError, match="FP8 SLA.*BlockSparseAttentionV3.*q_dequant_scale"):
        make_impl(backend_kwargs={"sla": {"precision": "fp8"}})


@pytest.mark.parametrize(
    "options",
    [
        {"role": "minimax_h3.token_refiner"},
        {"prefix": "token_refiner.blocks.0.attn"},
        {"causal": True},
        {"qkv_layout": "BHSD"},
        {"num_kv_heads": 1},
        {"softmax_scale": 1.0},
    ],
)
def test_unsupported_attention_contract(impl, options):
    with pytest.raises(ValueError, match="SLA|MindIE"):
        make_impl(**options)


@pytest.mark.parametrize("case", ["mask", "ranges", "unequal", "empty", "packed", "batch", "dtype"])
def test_reject_unsupported_metadata(impl, case):
    q = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)
    md = metadata()
    if case == "mask":
        md.attn_mask = torch.ones(1, 8, dtype=torch.bool)
    elif case == "ranges":
        md.query_ranges = ()
    elif case == "unequal":
        md.packed_padding = PackedPaddingMetadata(5, 6, torch.tensor([0, 5]), torch.tensor([0, 6]))
    elif case == "empty":
        md = metadata(0)
    elif case == "packed":
        md = AttentionMetadata(extra={"cu_seqlens_q": torch.tensor([0, 4, 8])})
    elif case == "batch":
        q = q.expand(2, -1, -1, -1)
    elif case == "dtype":
        q = q.float()
    with pytest.raises(ValueError, match="SLA|H3"):
        impl.forward_npu(q, q, q, md)
    assert not impl.sla_module.calls


def test_provider_error_is_not_dense_fallback(impl, monkeypatch):
    def fail(*args):
        raise RuntimeError("provider failed")

    monkeypatch.setattr(impl.sla_module, "forward", fail)
    q = torch.randn(1, 8, 2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="provider failed"):
        impl.forward_npu(q, q, q, metadata())


@pytest.mark.parametrize(
    "role,prefix",
    [
        ("self", "blocks.0.attn1"),
        ("self", "blocks.0.attn"),
        ("minimax_h3.token_refiner", "token_refiner.blocks.0.attn"),
    ],
)
def test_non_h3_roles_rejected_before_provider(monkeypatch, role, prefix):
    def unexpected_provider():
        pytest.fail("Unsupported caller reached MindIE-SD provider construction")

    monkeypatch.setattr(sla_attn, "_mindiesd_sla_cls", unexpected_provider)
    with pytest.raises(ValueError, match="MiniMax-H3 DiT blocks only"):
        make_impl(role=role, prefix=prefix)

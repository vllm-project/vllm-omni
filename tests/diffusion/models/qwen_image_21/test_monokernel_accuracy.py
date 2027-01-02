# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the stage boundaries, shared storage and BF16 data flow on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.catlass.bf16.binding import HIDDEN, ROW_BYTES, DecodePlan

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(("height", "width"), [(528, 528), (1024, 1168), (1168, 1024)])
def test_checker_uses_model_coordinates_for_odd_grids(height: int, width: int):
    from benchmarks.monokernel.qwen_image_21.check import target_rope

    freqs = target_rope(height, width, 28, device="cpu")
    h, w = height // 16, width // 16
    assert freqs.shape == (h * w, 64)
    corners = torch.tensor([[28, -(h - h // 2), -(w - w // 2)], [28, h // 2 - 1, w // 2 - 1]], dtype=torch.float32)
    torch.testing.assert_close(freqs[[0, -1]][:, [0, 8, 36]], torch.polar(torch.ones_like(corners), corners))


def _binding(m, p, device="meta"):
    binding = object.__new__(DecodePlan)
    binding.m = m
    binding.p = p
    binding.device = torch.device(device)
    binding.workspace = torch.empty(0, device=device, dtype=torch.uint8)
    return binding


@pytest.mark.parametrize(
    ("m", "p"),
    [
        (1, 0),
        (17, 28),
        (383, 128),
        (384, 129),
        (385, 4128),
        (4608, 0),
        (4609, 28),
        (6145, 4128),
        (16384, 28),
        (65536, 65536),
        (131072, 0),
    ],
)
@pytest.mark.parametrize("fa_bytes", [64, 128 * 1024**2])
def test_workspace_layout(m, p, fa_bytes):
    binding = _binding(m, p)
    window = min(m, 4608)
    binding._bind_buffers(window, fa_bytes)
    padded = (m + p + 127) // 128 * 128
    assert binding.q.shape == (1, m, 32, 128)
    assert binding.k.shape == binding.v.shape == (1, m + p, 32, 128)
    assert binding.attn.storage_offset() == 0
    assert binding.fa_tmp.storage_offset() == binding.attn.nbytes == m * ROW_BYTES
    assert binding.fa_tmp.nbytes == fa_bytes
    q = binding.q.storage_offset() * 2
    assert q >= (m + 3 * window) * ROW_BYTES
    assert q >= m * ROW_BYTES + fa_bytes
    assert binding.k.storage_offset() * 2 == q + m * ROW_BYTES
    assert binding.v.storage_offset() * 2 == q + (m + padded) * ROW_BYTES
    assert binding.workspace.nbytes >= (m + 6 * window) * ROW_BYTES
    assert binding.workspace.nbytes == q + (m + 2 * padded) * ROW_BYTES
    assert binding.workspace.nbytes <= (5 * m + 2 * padded) * ROW_BYTES + fa_bytes


def test_external_attention_scratch_keeps_only_local_ffn_window():
    binding = _binding(8192, 4128)
    binding._bind_buffers(4608, 128 * 1024**2, external=True)
    assert binding.workspace.nbytes == (8192 + 6 * 4608) * ROW_BYTES
    assert not hasattr(binding, "fa_tmp")
    with pytest.raises(ValueError, match="window"):
        binding._bind_buffers(0, 0, external=True)


def test_launch_order_and_tensor_identity():
    binding = _binding(1, 1, "cpu")
    binding._bind_buffers(1, 64)
    binding._validate = Mock()
    binding.stream = Mock()
    binding._pre, binding._fa, binding._post = "pre", "fa", "post"
    binding.rope = binding.meta = object()
    weights = SimpleNamespace(**{name: object() for name in ("qkv", "norm_q", "norm_k", "out", "up", "gate", "down")})
    launches = []

    def run(stream, stage, dims, tensors):
        assert stream is binding.stream.npu_stream
        launches.append(stage)
        if stage == "pre":
            assert tensors[10] is binding.q and tensors[11] is binding.k and tensors[12] is binding.v
            tensors[10].fill_(3)
        if stage == "fa":
            assert tensors[0] is binding.q and tensors[1] is binding.k and tensors[2] is binding.v
            tensors[3].copy_(tensors[0] + 1)
        if stage == "post":
            assert tensors[1] is binding.attn
            tensors[-1].copy_(tensors[1].view_as(tensors[-1]) + tensors[0])

    binding._launch = run
    x = torch.ones(1, 1, HIDDEN, dtype=torch.bfloat16)
    y = binding(x, weights, (None,) * 4, None, None)
    assert launches == ["pre", "fa", "post"]
    binding.stream.synchronize.assert_called_once_with()
    assert torch.equal(y, x * 5)


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize("ulysses", [False, True])
@torch.inference_mode()
def test_prefill_bridges_and_owns_each_prefix(fail, ulysses):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.catlass.bf16.binding import _BRIDGE, _POST, _PRE
    from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.catlass.bf16.prefill import PrefillPlan
    from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.catlass.weights import BlockWeights
    from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import QwenImage21Attention

    plan = object.__new__(PrefillPlan)
    plan.m, plan.prefix_len = 3, 1
    plan.qkv = torch.empty((3, 1, 3, 32, 128), dtype=torch.bfloat16)
    plan.rope = plan.meta = plan.workspace = plan._phase = object()
    plan._dimensions = (1,)
    plan._validate_block = Mock()
    plan._attention_output = lambda out: out
    weights = [BlockWeights(*(object() for _ in range(7))) for _ in range(2)]
    metadata = AttentionMetadata(attn_mask=torch.ones(1, 1, 5, 5, dtype=torch.bool))
    cache: list[dict[str, dict[str, torch.Tensor]]] = [{"cond": {}}, {"cond": {}}]
    phases = []

    def submit(binding, dims, tensors):
        _, phase, prefix = dims
        phases.append(phase)
        assert prefix == 1
        if phase != _PRE:
            assert tensors[13].eq(len(phases) - 1).all()
            tensors[17].copy_(tensors[0] + 1)
        if phase != _POST:
            assert tensors[1] is weights[len(phases) - 1].qkv
            plan.qkv.fill_(len(phases))
            for dst, src in zip(tensors[18:], plan.qkv[1:], strict=True):
                dst.copy_(src[:, :prefix])

    def attend(q, k, v, md):
        assert md is not metadata and md.attn_mask is metadata.attn_mask
        assert metadata.joint_query is metadata.joint_key is metadata.joint_value is None
        assert all("uncond" not in entry for entry in cache)
        if ulysses:
            assert md.joint_strategy == "front" and not md.joint_sharded
            for src, joint, shard in zip(
                plan.qkv, (md.joint_query, md.joint_key, md.joint_value), (q, k, v), strict=True
            ):
                assert joint.shape == (1, 1, 32, 128) and joint.data_ptr() == src.data_ptr()
                assert shard.shape == (1, 2, 32, 128) and shard.data_ptr() == src[:, 1:].data_ptr()
            q = torch.cat((md.joint_query, q), dim=1)
        else:
            assert q.shape == k.shape == v.shape == (1, 3, 32, 128)
        if fail and len(phases) == 2:
            raise RuntimeError("attention failed")
        return q.clone()

    plan._submit = submit
    attention = QwenImage21Attention.__new__(QwenImage21Attention)
    torch.nn.Module.__init__(attention)
    attention.attn = attend
    blocks = [SimpleNamespace(attn=attention) for _ in weights]
    x = torch.zeros(1, 3, HIDDEN, dtype=torch.bfloat16)
    args = (x, blocks, weights, (None,) * 4, cache, "uncond", metadata)
    if fail:
        with pytest.raises(RuntimeError, match="attention failed"):
            plan(*args, ulysses=ulysses)
        assert cache == [{"cond": {}}, {"cond": {}}]
        return

    assert plan(*args, ulysses=ulysses).eq(2).all()
    assert phases == [_PRE, _BRIDGE, _POST]
    plan.qkv.zero_()
    for i, entry in enumerate(cache):
        assert entry["cond"] == {}
        for name in ("key", "value"):
            tensor = entry["uncond"][name]
            assert tensor.shape == (1, 1, 32, 128)
            assert tensor.eq(i + 1).all()

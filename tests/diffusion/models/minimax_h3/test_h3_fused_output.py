# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage of MiniMax H3 Image USP4 fused output dispatch and fallback."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.diffusion import h3_usp4 as h3_opt

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_projection_unsupported_shape_falls_back(monkeypatch):
    import sys

    import torch

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import prepare_fused_output, try_fused_output

    op = Mock(side_effect=AssertionError("unexpected projection fusion"))
    npu = SimpleNamespace(get_device_name=lambda _: "Ascend910B3")
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu, npu_all_to_all_matmul=op))
    weight = torch.nn.Parameter(torch.zeros(8, 8))
    block = SimpleNamespace(attn=SimpleNamespace(out_proj=SimpleNamespace(weight=weight)))
    assert not prepare_fused_output([block], torch.device("cpu"))
    state = SimpleNamespace(rows=1108, weight=weight)
    assert try_fused_output(torch.zeros(1, 3, 14, 128), object(), state) is None
    op.assert_not_called()


@pytest.mark.parametrize("rows", [1108, 1652, 4192])
def test_output_collective_and_view(monkeypatch, rows):
    import sys
    from unittest.mock import MagicMock

    import torch

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import try_fused_output

    dev = SimpleNamespace(type="npu")
    out = MagicMock(shape=(1, 4 * rows, 14, 128), device=dev, dtype=torch.bfloat16)
    weight = MagicMock(shape=(5376, 7168), device=dev, dtype=torch.bfloat16)
    group = Mock()
    group._get_backend.return_value.get_hccl_comm_name.return_value = "test"
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g: 4)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda g: 0)
    projected = Mock()
    op = Mock(return_value=(projected, None))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_all_to_all_matmul=op))
    state = h3_opt._State(weight=weight, rows=rows)
    result = try_fused_output(out, group, state)
    op.assert_called_once_with(
        out.reshape.return_value.contiguous.return_value,
        weight.T,
        "test",
        4,
        all2all_axes=[-2, -1],
        all2all_out_flag=False,
    )
    assert result is projected.reshape.return_value
    projected.reshape.assert_called_once_with(1, -1, 42, 128)


@pytest.mark.parametrize("mode", ["fused", "fallback", "hook", "global_hook", "global_pre", "disabled", "failure"])
def test_reverse_exchange_and_output_projection_are_applied_once(monkeypatch, mode):
    """Exercise the model and Ulysses consumers together without running a collective."""
    import torch

    from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention, _UlyssesCtx
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention, UnquantizedLinearMethod
    from vllm_omni.platforms.npu.models import minimax_h3_image_kernels as kernels

    rows = 1108
    ctx = _UlyssesCtx(name="ulysses", ulysses_pg=Mock(), scatter_idx=2, gather_idx=1, use_sync=False)
    heads = torch.empty(1, 4 * rows, 14, 128, device="meta")
    full = torch.empty(1, rows, 56, 128, device="meta")
    fused_output = torch.empty(1, rows, 42, 128, device="meta")
    reverse = Mock(return_value=full)
    strategy = SimpleNamespace(_reverse_seq_all_to_all=reverse)
    dispatch = Mock(return_value=fused_output if mode == "fused" else None)
    if mode == "failure":
        dispatch.side_effect = RuntimeError("collective failed")
    monkeypatch.setattr(kernels, "try_fused_output", dispatch)

    def attend(*args, **kwargs):
        return UlyssesParallelAttention.post_attention(strategy, heads, ctx)

    projection = Mock(return_value=(torch.empty(rows, 5376, device="meta"), None))
    projection.bias = None
    projection.weight = torch.empty(7168, 5376, device="meta").T
    projection.tp_size = 1
    projection._forward_hooks = {0: Mock()} if mode == "hook" else {}
    projection._forward_pre_hooks = {}
    if mode == "global_hook":
        monkeypatch.setattr(torch.nn.modules.module, "_global_forward_hooks", {0: Mock()})
    if mode == "global_pre":
        monkeypatch.setattr(torch.nn.modules.module, "_global_forward_pre_hooks", {0: Mock()})
    projection.quant_method = object.__new__(UnquantizedLinearMethod)
    layer = SimpleNamespace(
        attention=None,
        _project_qkv=Mock(return_value=(None,) * 5),
        _run_packed_attention_eager=attend,
        vdn=None,
        to_gate_compress=None,
        out_proj=projection,
        num_heads=56,
        head_dim=128,
    )

    @h3_opt.scoped
    def run(model):
        return MiniMaxH3Attention.forward(
            layer,
            torch.empty(rows, 5376, device="meta"),
            rope_table=None,
            cu_seqlens=torch.empty(2, device="meta"),
            max_seqlen=4 * rows,
        )

    model = SimpleNamespace(_h3_fused_output=mode != "disabled")
    if mode == "failure":
        with pytest.raises(RuntimeError, match="collective failed"):
            run(model)
        dispatch.assert_called_once()
        reverse.assert_not_called()
        projection.assert_not_called()
    else:
        assert run(model).shape == (rows, 5376)
        assert dispatch.call_count == int(mode in {"fused", "fallback"})
        assert reverse.call_count == projection.call_count == int(mode != "fused")
        if mode != "fused":
            assert projection.call_args.args[0].shape == (rows, 7168)
    assert h3_opt.ACTIVE.get() is None


@pytest.mark.parametrize(
    "change",
    [
        "disabled",
        "wrong_model",
        "wrong_tp",
        "wrong_usp",
        "wrong_sp",
        "device_count",
        "overlap",
        "uaa",
        "copy_engine",
        "nccl",
        "valid",
    ],
)
def test_attention_requires_opt_in_and_topology(change):
    config = SimpleNamespace(
        model_class_name="Other" if change == "wrong_model" else "MiniMaxH3ImagePipeline",
        additional_config={} if change == "disabled" else {"npu_h3_fused_output": True},
        num_gpus=8 if change == "device_count" else 4,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2 if change == "wrong_tp" else 1,
            ulysses_degree=2 if change == "wrong_usp" else 4,
            sequence_parallel_size=8 if change == "wrong_sp" else 4,
            ulysses_overlap_chunks=2 if change == "overlap" else 0,
            ulysses_mode="advanced_uaa" if change == "uaa" else "strict",
            ulysses_a2a_backend=change if change in ("copy_engine", "nccl") else "auto",
        ),
    )
    assert h3_opt.enabled(config) is (change in ("valid", "nccl"))


def test_missing_communication_name_falls_back(monkeypatch):
    import sys
    from unittest.mock import MagicMock

    import torch

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import try_fused_output

    op = Mock(side_effect=AssertionError("unexpected collective"))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_all_to_all_matmul=op))
    dev = SimpleNamespace(type="npu")
    output = MagicMock(shape=(1, 4432, 14, 128), device=dev, dtype=torch.bfloat16)
    weight = MagicMock(shape=(5376, 7168), device=dev, dtype=torch.bfloat16)
    group = Mock()
    group._get_backend.return_value = object()
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda g: 4)
    assert try_fused_output(output, group, h3_opt._State(weight=weight, rows=1108)) is None
    op.assert_not_called()


def test_request_state_restored_after_error():
    @h3_opt.scoped
    def run(model):
        assert h3_opt.ACTIVE.get() is not None
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        run(SimpleNamespace(_h3_fused_output=True))
    assert h3_opt.ACTIVE.get() is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""V2 MoE communication fields survive being stored on the forward context."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm_ascend")

from vllm_omni.platforms.npu.worker.npu_omni_model_runner import (
    resolve_registered_moe_comm_method,
    v2_extra_forward_attr,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_EXTRA = ("moe_comm_type", "moe_comm_method", "in_profile_run")


def test_v2_extra_reads_attribute_when_the_dict_omits_it():
    ctx = SimpleNamespace(additional_kwargs={}, moe_comm_type="alltoall")
    assert v2_extra_forward_attr(ctx, "moe_comm_type", _EXTRA) == "alltoall"


def test_v2_extra_prefers_an_explicit_dict_value():
    ctx = SimpleNamespace(additional_kwargs={"moe_comm_type": "mc2"}, moe_comm_type="alltoall")
    assert v2_extra_forward_attr(ctx, "moe_comm_type", _EXTRA) == "mc2"


def test_unshaped_lookup_uses_the_only_registered_method():
    method = object()
    methods = {("alltoall", (256, 128)): method}
    assert resolve_registered_moe_comm_method(methods, "alltoall", (0, 0)) is method
    assert resolve_registered_moe_comm_method(methods, "allgather", (0, 0)) is None


def test_unshaped_lookup_stays_unset_when_shapes_differ():
    methods = {("alltoall", (256, 128)): object(), ("alltoall", (64, 32)): object()}
    assert resolve_registered_moe_comm_method(methods, "alltoall", (0, 0)) is None


def test_v2_extra_rejects_unknown_names():
    ctx = SimpleNamespace(additional_kwargs={})
    with pytest.raises(AttributeError, match="not extra"):
        v2_extra_forward_attr(ctx, "not_an_extra", _EXTRA)


@pytest.mark.parametrize(
    ("device", "selected", "has_mask", "expected"),
    [
        ("A3", "MC2", False, "ALLTOALL"),
        ("A3", "FUSED_MC2", False, "ALLTOALL"),
        ("A3", "MC2", True, "MC2"),
        ("A3", "FUSED_MC2", True, "FUSED_MC2"),
        ("A2", "MC2", False, "ALLGATHER"),
        ("A2", "ALLTOALL", False, "ALLTOALL"),
    ],
)
def test_diffusion_moe_falls_back_only_for_missing_mc2_mask(monkeypatch, device, selected, has_mask, expected):
    from vllm_ascend.ascend_forward_context import MoECommType

    from vllm_omni.platforms.npu.layers.moe import fused_moe

    mask = object() if has_mask else None
    ctx = SimpleNamespace(additional_kwargs={"moe_comm_type": MoECommType[selected], "mc2_mask": mask})
    config = SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=True))
    monkeypatch.setattr(fused_moe._vllm_fc, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(fused_moe, "omni_get_ctx", lambda: SimpleNamespace(vllm_config=config))
    monkeypatch.setattr(fused_moe, "get_ascend_device_type", lambda: fused_moe.AscendDeviceType[device])
    monkeypatch.setattr(fused_moe, "get_ep_group", lambda: SimpleNamespace(world_size=4))

    fused_moe.fused_moe_forward_context_pre_hook(None, (), {})

    assert ctx.additional_kwargs["moe_comm_type"] is MoECommType[expected]
    assert ctx.additional_kwargs["mc2_mask"] is mask


@pytest.mark.parametrize("with_dp", [False, True])
def test_diffusion_moe_publishes_padding_bounds_once_per_forward(monkeypatch, with_dp):
    from vllm_omni.platforms.npu.layers.moe import fused_moe

    ctx = SimpleNamespace(additional_kwargs={"max_tokens_across_pcp": None, "max_tokens_across_dp": 0})
    pcp = SimpleNamespace(world_size=4, cpu_group=object())
    monkeypatch.setattr(fused_moe._vllm_fc, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(fused_moe.vllm_parallel_state, "_PCP", pcp)
    monkeypatch.setattr(fused_moe, "get_dp_group", lambda: SimpleNamespace(world_size=2))
    gathered = []

    def gather(output, count, group):
        assert group is pcp.cpu_group
        gathered.append(count)
        output[:] = [count, count + 1, count, count]

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)

    # Prompt tokens disappear after the first denoising step.
    for step, tokens in enumerate((11, 7), start=1):
        fused_moe.reset_fused_moe_forward_context()
        assert ctx.additional_kwargs.get("max_tokens_across_pcp") is None
        if with_dp:
            ctx.dp_metadata = SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([tokens, tokens + 2]))
            assert ctx.additional_kwargs.get("max_tokens_across_dp") == (0 if step == 1 else None)
        hidden_states = torch.empty(tokens, 8)
        for _ in range(2):
            fused_moe._set_max_tokens(ctx, hidden_states)
        count = (tokens + 2) * 2 if with_dp else tokens
        assert len(gathered) == step
        assert gathered[-1] == count
        assert ctx.max_tokens_across_pcp == ctx.additional_kwargs["max_tokens_across_pcp"] == count + 1
        if with_dp:
            assert ctx.max_tokens_across_dp == ctx.additional_kwargs["max_tokens_across_dp"] == tokens + 2
        else:
            assert ctx.additional_kwargs["max_tokens_across_dp"] == 0

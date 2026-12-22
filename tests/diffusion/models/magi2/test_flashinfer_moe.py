# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
import sys
from types import ModuleType

import pytest
import torch
from vllm.platforms.interface import DeviceCapability

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe
from vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe import Magi2MultiHeadMoE
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoE as NativeMoE
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoEConfig
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


def make_layer(dim, device):
    with torch.device(device):
        layer = Magi2MultiHeadMoE(
            Magi2MultiHeadMoEConfig(2 * dim, 2, 8, 4, 128, torch.bfloat16, route_scale=4.9),
            ep_group=Magi2ParallelGroup(None, 1, 0),
        )
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(std=0.05)
    return layer.eval()


@pytest.mark.cpu
def test_unsupported_gpu_fails_before_importing_flashinfer(monkeypatch):
    monkeypatch.setattr(mh_moe.current_omni_platform, "get_device_capability", lambda _: DeviceCapability(8, 9))
    monkeypatch.setattr(mh_moe, "_flashinfer_ops", lambda: pytest.fail("unexpected import"))
    with pytest.raises(RuntimeError, match="SM89"):
        mh_moe.require_flashinfer_moe(0)


@pytest.mark.cpu
def test_missing_flashinfer_exports_report_installation(monkeypatch):
    monkeypatch.setattr(mh_moe.current_omni_platform, "get_device_capability", lambda _: DeviceCapability(9, 0))
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", ModuleType("flashinfer.fused_moe"))
    mh_moe._flashinfer_ops.cache_clear()
    with pytest.raises(RuntimeError, match="flashinfer-ai/flashinfer#10199"):
        mh_moe.require_flashinfer_moe(0)


@pytest.mark.cpu
def test_host_checkpoint_and_forward_do_not_require_flashinfer(monkeypatch):
    layer = make_layer(8, "cpu")
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe._flashinfer_ops",
        lambda: pytest.fail("host checkpoint should not import the CUDA backend"),
    )
    layer.prepare_bf16_weights()
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    assert torch.isfinite(layer(x)).all()
    assert {"W_gate", "W_up", "W_down"} <= layer.state_dict().keys()


CUDA_DEVICE = pytest.param("cuda", marks=hardware_marks(res={"cuda": ["H100", "H200", "B200", "RTX5090"]}, num_cards=1))


def _require_supported_gpu():
    if not mh_moe.current_omni_platform.is_cuda():
        pytest.skip("requires NVIDIA CUDA")
    capability = mh_moe.current_omni_platform.get_device_capability(torch.accelerator.current_device_index())
    if capability.major not in (9, 10, 12):
        pytest.skip("FlashInfer multi-head latent MoE requires SM90, SM100 or SM120/121")
    return capability


@pytest.mark.parametrize("dim", [256, 512])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.nvidia_only
@pytest.mark.parametrize("device", [CUDA_DEVICE])
@torch.inference_mode()
def test_flashinfer_forward_reload_and_bias(dim, resident, device, monkeypatch):
    capability = _require_supported_gpu()
    if capability.major == 12 and dim == 512 and os.getenv("MAGI2_TEST_SM120_WIDE") != "1":
        pytest.skip("extended SM120 revision required; set MAGI2_TEST_SM120_WIDE=1 to run")
    import flashinfer.fused_moe as fi

    torch.manual_seed(419)
    layer = make_layer(dim, device)
    x = torch.randn(19, 2, dim, dtype=torch.bfloat16, device=device)
    state = {name: value.cpu().clone() for name, value in layer.state_dict().items()}
    if not resident:
        layer.enable_weight_streaming()
    layer.prepare_bf16_weights()
    for bias_name, sign in (("ema", 1), ("main", -1)):
        monkeypatch.setenv("MAGI2_ROUTER_BIAS_SOURCE", bias_name)
        monkeypatch.setenv("MAGI2_DETERMINISTIC", "0")
        state["W_down"].mul_(sign)
        layer.load_state_dict(state)
        packed = fi.prepare_multi_head_latent_moe_weights(
            *(state[name].to(device) for name in ("W_gate", "W_up", "W_down")),
            state["gate"].reshape(2, 8, dim).to(device),
        )
        key = "router.expert_bias_ema" if bias_name == "ema" else "router.expert_bias"
        expected = fi.multi_head_latent_moe(x, packed, state[key].reshape(2, 8).to(device), top_k=4, route_scale=4.9)
        actual = layer(x.flatten(1)).reshape_as(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        prepared = layer._prepared
        monkeypatch.setenv("MAGI2_DETERMINISTIC", "1")
        assert torch.equal(layer(x.flatten(1)).reshape_as(x), actual)
        assert layer._prepared is prepared
        reference = NativeMoE(layer.config, ep_group=layer.ep_group)
        reference.load_state_dict(state)
        oracle = reference(x.cpu().flatten(1)).reshape_as(x).float()
        assert (actual.cpu().float() - oracle).norm() < 0.01 * oracle.norm()
        if resident:
            assert layer.W_gate.device.type == "cpu"
            assert layer._prepared is not None
        else:
            assert layer._prepared is None
        assert layer._local_forward(x[:0]).shape == x[:0].shape
    if resident:
        from vllm_omni.diffusion.models.magi2.pipeline_magi2 import Magi2Pipeline

        pipe = Magi2Pipeline.__new__(Magi2Pipeline)
        torch.nn.Module.__init__(pipe)
        pipe._is_output_rank = True
        pipe._transformer_is_layerwise_offloaded = False
        pipe._text_encoder_tp = 1
        pipe.device_str = device
        dense = torch.nn.Linear(2, 2, device=device)
        pipe.transformer = torch.nn.ModuleList([layer, dense])
        host_weights = [w.detach() for w in (layer.W_gate, layer.W_up, layer.W_down)]
        with pipe._conditioning_memory_window():
            assert layer._prepared is None
            assert dense.weight.device.type == "cpu"
        assert dense.weight.is_cuda
        assert layer._prepared is not None
        for before, after in zip(host_weights, (layer.W_gate, layer.W_up, layer.W_down), strict=True):
            assert before.data_ptr() == after.data_ptr()
        assert torch.equal(layer(x.flatten(1)).reshape_as(x), actual)
    for name, value in layer.cpu().state_dict().items():
        assert torch.equal(value, state[name])


@pytest.mark.nvidia_only
@pytest.mark.parametrize("device", [CUDA_DEVICE])
@torch.inference_mode()
def test_hsdp_ignored_experts_reuse_and_streamed_overwrite(device):
    _require_supported_gpu()

    layer = make_layer(256, "cpu")
    layer.prepare_bf16_weights()
    layer.to(device)
    prepared = layer._prepared
    assert prepared is not None
    x = torch.randn(19, 512, dtype=torch.bfloat16, device=device)
    expected = layer(x)
    assert layer._prepared is prepared

    streamed = make_layer(256, device)
    streamed.enable_weight_streaming()
    streamed.load_state_dict(layer.state_dict())
    assert torch.equal(streamed(x), expected)
    streamed.W_down.zero_()
    assert not streamed(x).count_nonzero()
    assert streamed._prepared is None

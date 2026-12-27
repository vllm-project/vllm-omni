# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 Preview mHC: operator boundaries, BF16 rounding and branch fallback."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2 import modeling_magi2 as model
from vllm_omni.diffusion.models.magi2.layers.npu import mhc
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


class _Layer(model.Magi2TransformerLayer):
    """Build only mHC parameters, without allocating attention or expert weights."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.config = model.Magi2PreviewConfig()
        self._init_mhc(1)
        for parameter in self.parameters():
            torch.nn.init.zeros_(parameter)


@pytest.fixture
def case(monkeypatch):
    """Use gates that cancel only when both are rounded to BF16 before the contraction."""
    monkeypatch.setattr(mhc, "is_a5", lambda device: True)
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    adapter = mhc.PreviewMHC()
    ops = Mock()
    ops.get_npu_format.return_value = 2
    adapter._ops = ops
    monkeypatch.setattr(model, "mhc_ops", adapter)
    x = torch.ones(2, 4, 3072, dtype=torch.bfloat16)
    x[:, 1] = -1
    read = torch.zeros(2, 4)
    read[:, 0], read[:, 1] = 0.5001, 0.5
    gated = torch.arange(32, dtype=torch.float32).view(2, 4, 4)
    ops.npu_mhc_pre.return_value = (x[:, 0], torch.full((2, 4), 1.125), gated, None, None, read)
    ops.npu_mhc_sinkhorn.return_value = (gated.flip(-1) / 32,)
    ops.npu_mhc_post.return_value = x + 1
    return _Layer(), x, ops


@torch.no_grad()
def _nonzero_inputs(layer, tokens):
    """Give both branches distinct projections, gates and biases without changing the global RNG."""
    rng = torch.Generator().manual_seed(42)
    for parameter in layer.parameters():
        parameter.uniform_(-0.25, 0.25, generator=rng)
    return torch.empty(tokens, 4, 3072).uniform_(0.25, 1.0, generator=rng).bfloat16()


@pytest.mark.cpu
@pytest.mark.parametrize("branch", ["attn", "mlp"])
@torch.no_grad()
def test_mhc_pre_parameters(case, branch):
    layer, _, ops = case
    x = _nonzero_inputs(layer, 2)
    weights, _ = layer._prepare_branch(x, branch, None)
    assert isinstance(weights, model.MHCWeights)
    ops.npu_mhc_pre.assert_called_once()
    call = ops.npu_mhc_pre.call_args
    streams, phi, scales, biases = call.args
    assert streams is x
    torch.testing.assert_close(phi.T, getattr(layer, f"mhc_phi_fused_{branch}"), rtol=0, atol=0)
    assert scales.shape == (3,)
    packed_bias = biases.split((4, 4, 16))
    for i, name in enumerate(("pre", "post", "res")):
        alpha = getattr(layer, f"mhc_alpha_{name}_{branch}")
        torch.testing.assert_close(scales[i], alpha[0] * (x[0].numel() ** -0.5), rtol=0, atol=0)
        bias = getattr(layer, f"mhc_bias_{name}_{branch}")
        torch.testing.assert_close(packed_bias[i], bias.flatten(), rtol=0, atol=0)
    torch.testing.assert_close(call.kwargs["gamma"], 1 + layer.mhc_norm.weight.view(4, 3072), rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.parametrize("branch", ["attn", "mlp"])
@torch.no_grad()
def test_mhc_pre_rounding_and_matrix_orientation(case, branch):
    layer, x, ops = case
    weights, hin = layer._prepare_branch(x, branch, None)
    assert isinstance(weights, model.MHCWeights)
    assert hin.dtype == x.dtype and hin.shape == (2, 3072)
    torch.testing.assert_close(hin, torch.zeros_like(hin), atol=0, rtol=0)
    pre = ops.npu_mhc_pre.call_args
    assert pre.kwargs["out_flag"] == 1 and pre.kwargs["inner_precise"] == 0
    assert pre.args[1].shape == (24, 12288) and pre.args[1].is_contiguous()
    torch.testing.assert_close(pre.kwargs["gamma"], torch.ones(4, 3072))
    gated = ops.npu_mhc_pre.return_value[2]
    sk = ops.npu_mhc_sinkhorn.call_args
    torch.testing.assert_close(sk.args[0], gated.transpose(1, 2))
    assert sk.args[0].is_contiguous() and sk.kwargs["num_iters"] == 20
    matrix = ops.npu_mhc_sinkhorn.return_value[0]
    torch.testing.assert_close(weights.residual, matrix.transpose(1, 2).bfloat16())
    y = x[:, 0]
    assert layer._connect(x, y, branch, weights) is ops.npu_mhc_post.return_value
    _, res, out, post = ops.npu_mhc_post.call_args.args
    assert res.is_contiguous() and out.is_contiguous()
    torch.testing.assert_close(res, matrix.bfloat16().float())
    torch.testing.assert_close(post, torch.full((2, 4), 1.125))


@pytest.mark.cpu
@pytest.mark.parametrize(
    "reason",
    [
        "off",
        "compile",
        "deterministic",
        "device",
        "missing",
        "format",
        "multimodal",
        "fp16",
        "fp32",
        "strided",
        "empty",
        "grad",
        "wrong_dim",
    ],
)
def test_mhc_bypass(case, monkeypatch, reason):
    layer, x, ops = case
    if reason == "off":
        monkeypatch.setattr(model, "mhc_ops", None)
    elif reason == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    elif reason == "deterministic":
        monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    elif reason == "device":
        monkeypatch.setattr(mhc, "is_a5", lambda device: False)
    elif reason == "missing":
        ops.npu_mhc_sinkhorn = None
    elif reason == "format":
        ops.get_npu_format.return_value = 3
    elif reason == "multimodal":
        layer.mhc_norm.num_modality = 3
    elif reason in ("fp16", "fp32"):
        x = x.half() if reason == "fp16" else x.float()
    elif reason == "strided":
        x = torch.empty(2, 3072, 4, dtype=x.dtype).transpose(1, 2)
    elif reason == "empty":
        x = x[:0]
    elif reason == "wrong_dim":
        x = x[:, :, :64].contiguous()
    layer._branch_logits = Mock()
    layer._branch_input = Mock()
    with torch.set_grad_enabled(reason == "grad"):
        logits, hin = layer._prepare_branch(x, "attn", None)
    assert logits is layer._branch_logits.return_value and hin is layer._branch_input.return_value
    ops.npu_mhc_pre.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("fault", ["pre_schema", "pre_result", "sinkhorn_result", "read_nan", "post_inf", "nan", "inf"])
@torch.no_grad()
def test_mhc_invalid_preparation_recomputes_native_branch(case, fault):
    layer, x, ops = case
    if fault == "pre_schema":
        ops.npu_mhc_pre.side_effect = TypeError("got an unexpected keyword argument 'out_flag'")
    elif fault == "pre_result":
        ops.npu_mhc_pre.return_value = (x,)
    elif fault in ("read_nan", "post_inf"):
        index = 5 if fault == "read_nan" else 1
        ops.npu_mhc_pre.return_value[index][0, 0] = float(fault.split("_")[1])
    elif fault == "sinkhorn_result":
        ops.npu_mhc_sinkhorn.return_value = (torch.empty(1),)
    else:
        ops.npu_mhc_sinkhorn.return_value[0][0, 0, 0] = float(fault)
    logits, hin = layer._prepare_branch(x, "attn", None)
    assert not isinstance(logits, model.MHCWeights)
    torch.testing.assert_close(hin, torch.ones_like(hin))
    out = layer._connect(x, hin, "attn", logits)
    torch.testing.assert_close(out, torch.full_like(x, 1.5))
    ops.npu_mhc_post.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("fault", ["unsupported", "shape", "dtype", "format"])
@torch.no_grad()
def test_mhc_post_fallback_reuses_prepared_weights(case, fault):
    layer, x, ops = case
    weights, y = layer._prepare_branch(x, "mlp", None)
    if fault == "unsupported":
        ops.npu_mhc_post.side_effect = NotImplementedError()
    elif fault == "format":
        ops.get_npu_format.return_value = 3
    else:
        ops.npu_mhc_post.return_value = x[:1] if fault == "shape" else x.float()
    actual = layer._connect(x, y, "mlp", weights)
    expected = layer.mhc_handler.hyper_connect(x, y, *weights)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    ops.npu_mhc_pre.assert_called_once()


@pytest.mark.cpu
@pytest.mark.parametrize(
    "op, schema",
    [
        ("npu_mhc_pre", "(Tensor x, Tensor phi, Tensor alpha, Tensor bias, *, Tensor? gamma=None) -> Tensor"),
        ("npu_mhc_sinkhorn", "(Tensor x, *, float eps=0., int num_iters=20, int old_flag=0) -> Tensor"),
        ("npu_mhc_post", "(Tensor x, Tensor h_res, Tensor h_out) -> Tensor"),
    ],
)
@torch.no_grad()
def test_mhc_legacy_dispatcher_schema(case, op, schema):
    """Use the PyTorch dispatcher to reject the call before any device kernel runs."""
    layer, x, ops = case
    lib = torch.library.Library("magi2_mhc_test", "FRAGMENT")
    lib.define(op + schema)
    legacy = Mock(wraps=getattr(torch.ops.magi2_mhc_test, op))
    setattr(ops, op, legacy)

    state, hin = layer._prepare_branch(x, "attn", None)
    out = layer._connect(x, hin, "attn", state)
    legacy.assert_called_once()
    ops.npu_mhc_pre.assert_called_once()
    if op == "npu_mhc_post":
        assert isinstance(state, model.MHCWeights)
        torch.testing.assert_close(out, layer.mhc_handler.hyper_connect(x, hin, *state), atol=0, rtol=0)
    else:
        assert not isinstance(state, model.MHCWeights)
        torch.testing.assert_close(hin, torch.ones_like(hin))
        torch.testing.assert_close(out, torch.full_like(x, 1.5))
        ops.npu_mhc_post.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("op", ["npu_mhc_pre", "npu_mhc_sinkhorn", "npu_mhc_post"])
@pytest.mark.parametrize("message", ["NPU out of memory", "device execution failed"])
@torch.no_grad()
def test_mhc_runtime_errors_propagate(case, op, message):
    layer, x, ops = case
    getattr(ops, op).side_effect = RuntimeError(message)
    with pytest.raises(RuntimeError, match=message):
        weights, y = layer._prepare_branch(x, "attn", None)
        layer._connect(x, y, "attn", weights)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "message",
    [
        "Unknown keyword argument 'out_flag' for operator 'aten::other'.",
        "aten::other() expected at most 2 argument(s) but received 3 argument(s).",
    ],
)
@torch.no_grad()
def test_mhc_unrelated_schema_error_propagates(case, message):
    layer, x, ops = case
    ops.npu_mhc_pre.side_effect = RuntimeError(message)
    with pytest.raises(RuntimeError) as exc:
        layer._prepare_branch(x, "attn", None)
    assert str(exc.value) == message


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("enabled", [False, True])
def test_mhc_startup(enabled):
    env = os.environ.copy()
    env.pop("MAGI2_MHC_FUSION", None)
    env.pop("PYTHONOPTIMIZE", None)
    if enabled:
        env["MAGI2_MHC_FUSION"] = "1"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from vllm_omni.diffusion.models.magi2.modeling_magi2 import mhc_ops; "
            f"assert (mhc_ops is not None) == {enabled}",
        ],
        cwd=Path(__file__).resolve().parents[4],
        env=env,
        check=True,
        timeout=300,
    )


@pytest.fixture
def real_adapter(monkeypatch):
    if not mhc.is_a5() or not torch.npu.is_available():
        pytest.skip("requires Ascend 950")
    adapter = mhc.PreviewMHC()
    if not adapter._has_ops():
        pytest.skip("requires the three mHC operators")
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: False)
    return adapter


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("branch", ["attn", "mlp"])
@torch.inference_mode()
def test_mhc_nonzero_against_native(real_adapter, monkeypatch, branch):
    layer = _Layer()
    x = _nonzero_inputs(layer, 128).to("npu")
    layer.to("npu")
    y = x[:, 2].contiguous()
    logits = layer._branch_logits(x, branch, None)
    expected_hin = layer._branch_input(x, branch, logits)
    expected_out = layer._connect(x, y, branch, logits)
    monkeypatch.setattr(model, "mhc_ops", real_adapter)
    weights, hin = layer._prepare_branch(x, branch, None)
    assert isinstance(weights, model.MHCWeights)
    torch.testing.assert_close(hin, expected_hin)
    monkeypatch.setattr(
        layer.mhc_handler, "hyper_connect", Mock(side_effect=AssertionError("unexpected Post fallback"))
    )
    torch.testing.assert_close(layer._connect(x, y, branch, weights), expected_out)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@torch.inference_mode()
def test_mhc_real_operators(real_adapter, monkeypatch):
    """Zero logits give read=1/2, post=1 and a uniform 4x4 residual matrix."""
    adapter = real_adapter
    layer = _Layer().to("npu")
    x = torch.ones(128, 4, 3072, device="npu", dtype=torch.bfloat16)
    prepared = adapter.prepare(layer, x, "attn")
    assert prepared is not None
    weights, hin = prepared
    torch.testing.assert_close(hin, torch.full_like(hin, 2.0), atol=0, rtol=0)
    torch.testing.assert_close(weights.residual, torch.full_like(weights.residual, 0.25), atol=0, rtol=0)
    monkeypatch.setattr(
        layer.mhc_handler, "hyper_connect", Mock(side_effect=AssertionError("unexpected Post fallback"))
    )
    actual = adapter.connect(layer, x, hin, weights)
    torch.testing.assert_close(actual, torch.full_like(x, 3.0), atol=0, rtol=0)

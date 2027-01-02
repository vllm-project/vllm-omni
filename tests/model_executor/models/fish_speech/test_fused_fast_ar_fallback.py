# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""When the fused Fast AR is used, when it falls back, and what a weight reload does. Random weights, CPU only."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from tests.helpers.stage_config import get_deploy_config_path
from tests.model_executor.models.fish_speech.fast_ar_loader import (
    RESIDUAL,
    make_inputs,
    random_fast_ar,
    randomize,
    single_rank,
)
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.model_executor.models.fish_speech import fish_speech_fast_ar
from vllm_omni.model_executor.models.fish_speech.fish_speech_slow_ar import FishSpeechSlowARForConditionalGeneration
from vllm_omni.model_executor.models.fish_speech.fused_fast_ar import FusedFastAR, _check_logits

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SETTING = "fish_speech_fused_fast_ar"
ON = {SETTING: True}
FISH_YAMLS = sorted(path.name for path in Path(get_deploy_config_path("fish_omni.yaml")).parent.glob("fish_*.yaml"))
SAMPLING = dict(temperature=0.8, top_k=30, top_p=0.9)


@pytest.fixture(scope="module", autouse=True)
def _single_rank():
    with single_rank():
        yield


@pytest.fixture
def warnings_logged(monkeypatch):
    messages: list[str] = []
    monkeypatch.setattr(fish_speech_fast_ar.logger, "warning", lambda message, *args: messages.append(message % args))
    return messages


@pytest.fixture
def supported(monkeypatch):
    """A machine that looks supported, without running a GPU kernel."""
    monkeypatch.setattr(fish_speech_fast_ar, "_is_nvidia_gpu", lambda device: True)
    monkeypatch.setattr(fish_speech_fast_ar, "HAS_TRITON", True)
    monkeypatch.setattr(FusedFastAR, "warmup", lambda self, batch_sizes: None)


def _codes(fast_ar):
    hid, sem, _ = make_inputs(3, seed=1, hidden=fast_ar.slow_ar_config.hidden_size, device="cpu")
    return fast_ar(hid.to(fast_ar.fast_embeddings.weight.dtype), sem + 1000, seed=5, **SAMPLING)


def _addresses(fused):
    return {name: tensor.data_ptr() for name, tensor in fused._weights.items()}


def _stage_config(extra=None, additional=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(stage_connector_config={"name": "SharedMemoryConnector", "extra": extra or {}}),
        additional_config=additional or {},
    )


@pytest.mark.parametrize("filename", FISH_YAMLS)
def test_no_shipped_yaml_turns_it_on(filename):
    deploy = load_deploy_config(get_deploy_config_path(filename))
    options = [connector.get("extra") or {} for connector in (deploy.connectors or {}).values()]
    options += [stage.engine_extras.get("additional_config") or {} for stage in deploy.stages]
    assert all(SETTING not in option for option in options)


@pytest.mark.parametrize("value", [True, False])
def test_yaml_overlay_sets_it(tmp_path, value):
    base = get_deploy_config_path("fish_qwen3_omni_high_concurrency_single_gpu.yaml")
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        f"base_config: {base}\n"
        "connectors:\n  connector_of_shared_memory:\n    extra:\n"
        f"      {SETTING}: {str(value).lower()}\n"
    )
    extra = load_deploy_config(overlay).connectors["connector_of_shared_memory"]["extra"]
    assert extra["fish_speech_dac_dtype"] == "fp16"
    assert fish_speech_fast_ar._fused_fast_ar_requested(_stage_config(extra)) is value


def test_it_is_read_like_the_qwen_options():
    requested = fish_speech_fast_ar._fused_fast_ar_requested
    assert requested(_stage_config()) is False
    assert requested(_stage_config(additional=ON)) is True
    assert requested(_stage_config(extra={SETTING: False}, additional=ON)) is False


@pytest.mark.parametrize("value", ["true", "maybe", 1, 0, None])
def test_a_value_that_is_not_true_or_false_is_rejected(value):
    with pytest.raises(ValueError, match="fish_speech_fused_fast_ar must be true or false"):
        random_fast_ar("cpu", options={SETTING: value})


@pytest.mark.parametrize("options", [{}, {SETTING: False}])
def test_switch_off_builds_nothing(supported, warnings_logged, options):
    fast_ar = random_fast_ar("cpu", options=options)
    finalize_model_weights(fast_ar)
    assert fast_ar._fused is None
    assert warnings_logged == []
    talker = SimpleNamespace(fast_ar=fast_ar)
    assert not FishSpeechSlowARForConditionalGeneration.mtp_accepts_per_row_generators.fget(talker)


def test_supported_model_builds_with_the_scheduler_capacity(supported, warnings_logged):
    fast_ar = random_fast_ar("cpu", max_batch=7, options=ON)
    finalize_model_weights(fast_ar)
    assert fast_ar._fused.max_batch == 7
    assert warnings_logged == []


@pytest.mark.parametrize(
    "case,reason",
    [
        ("other_gpu", "not an NVIDIA CUDA GPU"),
        ("no_triton", "Triton is not available"),
        ("fp32", "weights are not BF16"),
        ("qk_norm", "attention has q/k norm"),
        ("projection", "Slow AR and Fast AR widths differ"),
    ],
)
def test_unsupported_setup_uses_the_original_path(supported, monkeypatch, warnings_logged, case, reason):
    model = {"fp32": {"dtype": torch.float32}, "projection": {"slow_dim": 64}}.get(case, {})
    fast_ar = random_fast_ar("cpu", options=ON, **model)
    expected = _codes(fast_ar)
    if case == "other_gpu":
        monkeypatch.setattr(fish_speech_fast_ar, "_is_nvidia_gpu", lambda device: False)
    elif case == "no_triton":
        monkeypatch.setattr(fish_speech_fast_ar, "HAS_TRITON", False)
    elif case == "qk_norm":
        monkeypatch.setattr(fast_ar.config, "attention_qk_norm", True)
    for _ in range(2):
        finalize_model_weights(fast_ar)
    assert fast_ar._fused is None
    assert warnings_logged == [f"Fish Speech Fast AR fused path not used: {reason}"]
    assert torch.equal(_codes(fast_ar), expected)


@pytest.mark.parametrize("nvidia,device,expected", [(True, "cuda", True), (False, "cuda", False), (True, "cpu", False)])
def test_amd_reports_cuda_devices_but_is_not_nvidia(monkeypatch, nvidia, device, expected):
    monkeypatch.setattr(fish_speech_fast_ar, "current_omni_platform", SimpleNamespace(is_cuda=lambda: nvidia))
    assert fish_speech_fast_ar._is_nvidia_gpu(torch.device(device)) is expected


@pytest.mark.parametrize(
    "sampling,batch,reason",
    [
        (dict(do_sample=False), 2, "sampling off or temperature 0"),
        (dict(temperature=0.0), 2, "sampling off or temperature 0"),
        (dict(seed=5), 3, "batch larger than the fused cache"),
    ],
)
def test_request_the_kernels_do_not_cover_uses_the_original_path(supported, warnings_logged, sampling, batch, reason):
    fast_ar = random_fast_ar("cpu", max_batch=2, options=ON)
    hid, sem, _ = make_inputs(batch, seed=2, hidden=96, device="cpu")
    expected = fast_ar(hid, sem + 1000, **sampling)
    finalize_model_weights(fast_ar)
    for _ in range(2):
        assert torch.equal(fast_ar(hid, sem + 1000, **sampling), expected)
    assert warnings_logged == [f"Fish Speech Fast AR fused path not used: {reason}"]


def test_reload_refreshes_the_tensors_a_captured_graph_reads(supported):
    fast_ar = random_fast_ar("cpu", options=ON)
    finalize_model_weights(fast_ar)
    fused = fast_ar._fused
    before, addresses = {name: t.clone() for name, t in fused._weights.items()}, _addresses(fused)

    randomize(fast_ar, seed=1)
    finalize_model_weights(fast_ar)

    assert fast_ar._fused is fused
    assert _addresses(fused) == addresses
    fresh = FusedFastAR(fast_ar, max_batch=4)._weights
    assert all(torch.equal(fused._weights[name], fresh[name]) for name in fresh)
    assert {name for name in fresh if torch.equal(fresh[name], before[name])} == {"cos_sin"}
    layer = fused.layers[1]
    assert all(layer[name] is fused._weights[f"layers.1.{name}"] for name in layer)


@pytest.mark.parametrize("bad", [[float("nan"), 1.0], [float("inf"), 1.0], [float("-inf"), float("-inf")]])
def test_bad_logits_fail_like_multinomial(bad):
    good = [1.0, float("-inf")]
    _check_logits(torch.tensor([good, good]), 0.8)
    with pytest.raises(RuntimeError) as original:
        torch.multinomial(torch.softmax(torch.tensor([good, bad]) / 0.8, dim=-1), num_samples=1)
    with pytest.raises(RuntimeError) as fused:
        _check_logits(torch.tensor([good, bad]), 0.8)
    assert str(fused.value) == str(original.value)


def test_a_frame_with_nan_logits_fails(supported, monkeypatch):
    fast_ar = random_fast_ar("cpu", options=ON)
    finalize_model_weights(fast_ar)
    logits = torch.zeros(3, RESIDUAL)
    monkeypatch.setattr(fast_ar._fused, "_pass", lambda x, batch, rows, first: x)
    monkeypatch.setattr(fast_ar._fused, "_sample", lambda logits, uniforms, codes, step, **sampling: logits)
    monkeypatch.setattr(fast_ar._fused, "_head", lambda rows: logits)
    _codes(fast_ar)
    logits[1, 7] = float("nan")
    with pytest.raises(RuntimeError, match="probability tensor contains"):
        _codes(fast_ar)

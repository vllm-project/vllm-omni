# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from vllm.lora.request import LoRARequest

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.cuda_graph import GraphedForward
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.graph import release_pipeline_denoise_graphs
from vllm_omni.diffusion.lora.manager import DiffusionLoRAManager
from vllm_omni.diffusion.models.ltx2.ltx2_audio_cuda_graph import (
    LTX2AudioCUDAGraphConfig,
    LTX2AudioGraphForward,
)
from vllm_omni.diffusion.models.ltx2.ltx2_audio_runtime import LTXAudioRuntime
from vllm_omni.diffusion.models.ltx2.ltx2_audio_transformer import LTX2AudioStaticConditioning
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import NewRequestData
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_config_defaults_and_preserves_unrelated_additional_config():
    assert LTX2AudioCUDAGraphConfig.from_additional_config(None) == LTX2AudioCUDAGraphConfig()
    assert LTX2AudioCUDAGraphConfig.from_additional_config({"unrelated": {"enabled": True}}) == (
        LTX2AudioCUDAGraphConfig()
    )
    assert LTX2AudioCUDAGraphConfig.from_additional_config(
        {
            "unrelated": {"enabled": True},
            "ltx2_audio_cuda_graph": {"enabled": True, "max_entries": 8},
        }
    ) == LTX2AudioCUDAGraphConfig(enabled=True, max_entries=8)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("additional_config", "error", "message"),
    [
        (True, TypeError, "additional_config must be a mapping"),
        ({"ltx2_audio_cuda_graph": None}, TypeError, "must be a mapping"),
        ({"ltx2_audio_cuda_graph": True}, TypeError, "must be a mapping"),
        ({"ltx2_audio_cuda_graph": {"enable": True}}, ValueError, "Unknown"),
        ({"ltx2_audio_cuda_graph": {"enabled": 1}}, TypeError, "enabled must be a bool"),
        ({"ltx2_audio_cuda_graph": {"max_entries": True}}, ValueError, "positive integer"),
        ({"ltx2_audio_cuda_graph": {"max_entries": 0}}, ValueError, "positive integer"),
        ({"ltx2_audio_cuda_graph": {"max_entries": "4"}}, ValueError, "positive integer"),
        ({"ltx2_audio_cuda_graph": {"audio_length_buckets": [1.0]}}, ValueError, "Unknown"),
    ],
)
def test_config_rejects_invalid_model_options(additional_config, error, message):
    with pytest.raises(error, match=message):
        LTX2AudioCUDAGraphConfig.from_additional_config(additional_config)


def _audio_graph_worker(graph_runner, *, with_lora_manager=True):
    worker = object.__new__(DiffusionWorker)
    worker.od_config = SimpleNamespace(diffusion_flashinfer_autotune=False)
    worker.model_runner = Mock(spec=DiffusionModelRunner)
    worker.model_runner.pipeline = nn.Module()
    worker.model_runner.pipeline.supports_dynamic_lora = graph_runner is None
    worker.model_runner.execute_model.return_value = DiffusionOutput(output=None)
    worker.lora_manager = (
        Mock(spec=DiffusionLoRAManager, pipeline=worker.model_runner.pipeline) if with_lora_manager else None
    )
    return worker


@pytest.mark.cpu
@pytest.mark.parametrize("graph_enabled", [False, True])
@pytest.mark.parametrize("with_lora_manager", [False, True])
@pytest.mark.parametrize("dp_envelope", [False, True])
def test_worker_rejects_audio_graph_lora_before_activation(monkeypatch, graph_enabled, with_lora_manager, dp_envelope):
    runner = object() if graph_enabled else None
    worker = _audio_graph_worker(runner, with_lora_manager=with_lora_manager)
    request = OmniDiffusionRequest(
        prompt="A piano melody",
        sampling_params=OmniDiffusionSamplingParams(
            lora_request=LoRARequest("audio", 1, "/unused/adapter"),
        ),
        request_id="audio-lora",
    )
    req = request
    if dp_envelope:
        monkeypatch.setattr("vllm_omni.diffusion.distributed.parallel_state.get_data_parallel_rank", lambda: 0)
        req = [NewRequestData(request_id=request.request_id, req=request)]
    if graph_enabled:
        old_manager = worker.lora_manager
        worker.init_lora_manager()
        assert worker.lora_manager is None
        assert worker.add_lora(request.sampling_params.lora_request) is False
        with pytest.raises(ValueError, match="Request-level LoRA is unsupported"):
            worker.execute_model(req, worker.od_config)
        worker.model_runner.execute_model.assert_not_called()
        if old_manager is not None:
            old_manager.close.assert_called_once_with()
            old_manager.set_request_adapters.assert_not_called()
    else:
        worker.execute_model(req, worker.od_config)
        worker.model_runner.execute_model.assert_called_once()
        if worker.lora_manager is not None:
            worker.lora_manager.set_request_adapters.assert_called_once_with(request.sampling_params.lora_request, 1.0)


class _TinyAudioTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False, dtype=torch.bfloat16, device="cuda")

    def forward(
        self,
        audio_hidden_states,
        audio_encoder_hidden_states,
        audio_timestep,
        *,
        audio_sigma,
        audio_coords,
        audio_attention_mask=None,
        audio_static_conditioning=None,
        attention_kwargs=None,
    ):
        if audio_static_conditioning is not None:
            audio_encoder_hidden_states = audio_static_conditioning.encoder_hidden_states
        out = self.proj(audio_hidden_states)
        out = out + audio_encoder_hidden_states.mean(dim=1, keepdim=True)
        out = out + audio_timestep.unsqueeze(-1).to(out.dtype) * 0.01
        out = out + audio_sigma[:, None, None].to(out.dtype) * 0.02
        if audio_static_conditioning is None:
            position = audio_coords[:, 0, :, :1]
        else:
            position = audio_static_conditioning.rotary_emb[0][:, 0, :, :1]
        out = out + position.to(out.dtype) * 0.03
        if audio_attention_mask is not None:
            out = out * audio_attention_mask.unsqueeze(-1)
        perturbation = (attention_kwargs or {}).get("ltx_perturbation_kwargs", {})
        if perturbation:
            out = out + perturbation["audio_self_attention_mask"] * 0.04
        return out


def _cuda_inputs(*, tokens=3, value=1.0, mask=True, perturb=True):
    batch = 2
    return {
        "audio_hidden_states": torch.full((batch, tokens, 4), value, dtype=torch.bfloat16, device="cuda"),
        "audio_encoder_hidden_states": torch.full((batch, 2, 4), value + 1, dtype=torch.bfloat16, device="cuda"),
        "audio_timestep": torch.full((batch, tokens), value + 2, dtype=torch.float32, device="cuda"),
        "audio_sigma": torch.full((batch,), value + 3, dtype=torch.float32, device="cuda"),
        "audio_coords": torch.full((batch, 1, tokens, 2), value + 4, dtype=torch.float32, device="cuda"),
        "audio_attention_mask": torch.ones(batch, tokens, dtype=torch.bool, device="cuda") if mask else None,
        "perturbation_mask": (
            torch.full((batch, 1, 1), value + 5, dtype=torch.bfloat16, device="cuda") if perturb else None
        ),
        "stg_blocks": [28] if perturb else None,
    }


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_worker_rejects_same_shape_lora_after_base_graph_warmup():
    runner = GraphedForward(LTX2AudioGraphForward(_TinyAudioTransformer().eval()), device=torch.device("cuda"))
    inputs = _cuda_inputs(value=1)
    inputs.pop("stg_blocks")
    inputs.pop("perturbation_mask")
    worker = _audio_graph_worker(runner)
    worker.model_runner.execute_model.side_effect = lambda req, **kwargs: DiffusionOutput(output=runner(**inputs))
    request = OmniDiffusionRequest(
        prompt="A piano melody",
        sampling_params=OmniDiffusionSamplingParams(),
        request_id="base-audio",
    )

    with torch.inference_mode():
        base_output = worker.execute_model(request, worker.od_config).output.clone()
        assert runner.captures == 1
        worker.lora_manager.set_request_adapters.reset_mock()
        request.sampling_params.lora_request = LoRARequest("audio", 1, "/unused/adapter")
        with pytest.raises(ValueError, match="Request-level LoRA is unsupported"):
            worker.execute_model(request, worker.od_config)
        worker.lora_manager.set_request_adapters.assert_not_called()
        assert runner.replays == 1

        request.sampling_params.lora_request = None
        next_output = worker.execute_model(request, worker.od_config).output
    torch.testing.assert_close(next_output, base_output, rtol=0, atol=0)
    assert runner.captures == 1
    assert runner.replays == 2


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_audio_pipeline_replays_new_conditioning_and_clears_graph():
    transformer = _TinyAudioTransformer().eval()
    runner = GraphedForward(LTX2AudioGraphForward(transformer), device=torch.device("cuda"))
    eager = SimpleNamespace(transformer=transformer)
    pipeline = SimpleNamespace(transformer=transformer, _denoise_graph_runner=runner, device=runner.device)
    with torch.inference_mode():
        for value in (1, 2):
            inputs = _cuda_inputs(value=value)
            inputs.pop("audio_attention_mask")
            inputs["audio_static_conditioning"] = LTX2AudioStaticConditioning(
                inputs["audio_encoder_hidden_states"] + 2,
                (inputs["audio_coords"] + 3, inputs["audio_coords"] + 4),
            )
            expected = LTXAudioRuntime._run_audio_transformer(eager, **inputs)
            actual = LTXAudioRuntime._run_audio_transformer(pipeline, **inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert runner.captures == 1
        assert runner.replays == 2
        release_pipeline_denoise_graphs(pipeline)
        assert runner.num_graphs == 0
        assert runner._pool is None
        LTXAudioRuntime._run_audio_transformer(pipeline, **inputs)
        assert runner.captures == 2


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_lazy_compile_runs_before_graph_sync_probe(monkeypatch):
    class Block(nn.Module):
        def forward(self, x):
            return x.sin() + 1

    class Transformer(nn.Module):
        _repeated_blocks = ["Block"]

        def __init__(self):
            super().__init__()
            self.block = Block()

        def prepare_regional_compile(self):
            pass

        def forward(self, audio_hidden_states, **kwargs):
            return self.block(audio_hidden_states)

    backend_calls = []

    def backend(gm, example_inputs, **kwargs):
        backend_calls.append(1)
        if torch.cuda.get_sync_debug_mode() == 2:
            raise RuntimeError("compiler invoked under sync debug mode")
        return gm.forward

    real_compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda model, *args, **kwargs: real_compile(model, *args, backend=backend))
    transformer = Transformer().eval()
    runner = GraphedForward(LTX2AudioGraphForward(transformer), device=torch.device("cuda"))
    pipeline = SimpleNamespace(
        transformer=transformer,
        _denoise_graph_runner=runner,
        od_config=SimpleNamespace(diffusion_compile_dynamic=True),
        _audio_cuda_graph_config=LTX2AudioCUDAGraphConfig(enabled=True),
    )
    inputs = _cuda_inputs()
    inputs.pop("audio_attention_mask")
    inputs["audio_static_conditioning"] = None
    with torch.inference_mode(), torch._dynamo.config.patch(suppress_errors=False):
        LTXAudioRuntime.setup_audio_cuda_graph_compile(pipeline)
        LTXAudioRuntime._run_audio_transformer(pipeline, **inputs)
    assert backend_calls
    assert runner.module.restore_eager is not None
    assert runner.captures == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_lazy_compile_failure_restores_eager_forward(monkeypatch):
    class Block(nn.Module):
        def forward(self, x):
            return x.sin() + 1

    class Transformer(nn.Module):
        _repeated_blocks = ["Block"]

        def __init__(self):
            super().__init__()
            self.block = Block()

        def prepare_regional_compile(self):
            pass

        def forward(self, audio_hidden_states, **kwargs):
            return self.block(audio_hidden_states)

    backend_calls = []

    def failing_backend(gm, example_inputs, **kwargs):
        backend_calls.append(1)
        raise RuntimeError("injected lazy compilation failure")

    real_compile = torch.compile

    def compile_with_failure(model, *args, **kwargs):
        return real_compile(model, *args, backend=failing_backend, **kwargs)

    transformer = Transformer().eval()
    runner = GraphedForward(LTX2AudioGraphForward(transformer), device=torch.device("cuda"))
    pipeline = SimpleNamespace(
        transformer=transformer,
        _denoise_graph_runner=runner,
        od_config=SimpleNamespace(diffusion_compile_dynamic=True),
        _audio_cuda_graph_config=LTX2AudioCUDAGraphConfig(enabled=True),
    )
    inputs = _cuda_inputs()
    original_forward = transformer.block.forward
    monkeypatch.setattr(torch, "compile", compile_with_failure)
    with torch.inference_mode(), torch._dynamo.config.patch(suppress_errors=False):
        expected = transformer(**inputs)
        LTXAudioRuntime.setup_audio_cuda_graph_compile(pipeline)
        assert not backend_calls  # torch.compile only installed lazy wrappers.
        first = runner(**inputs).clone()
        second = runner(**inputs).clone()
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, expected, rtol=0, atol=0)
        assert transformer.block.forward == original_forward
        assert len(backend_calls) == 1
        assert runner.captures == 1
        assert runner.replays == 2


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_audio_graph_capture_failure_keeps_serving_eager(monkeypatch):
    transformer = _TinyAudioTransformer().eval()
    runner = GraphedForward(LTX2AudioGraphForward(transformer), device=torch.device("cuda"))
    eager = SimpleNamespace(transformer=transformer)
    pipeline = SimpleNamespace(transformer=transformer, _denoise_graph_runner=runner)
    capture = Mock(side_effect=torch.OutOfMemoryError("injected capture failure"))
    monkeypatch.setattr(runner, "_capture_graph", capture)

    with torch.inference_mode():
        for tokens in (3, 4):
            inputs = _cuda_inputs(tokens=tokens)
            inputs.pop("audio_attention_mask")
            inputs["audio_static_conditioning"] = None
            expected = LTXAudioRuntime._run_audio_transformer(eager, **inputs)
            actual = LTXAudioRuntime._run_audio_transformer(pipeline, **inputs)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    capture.assert_called_once()
    assert not runner.enabled
    assert runner.eager_calls == 2


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("enabled", [False, True])
def test_audio_compile_warmup_failure_falls_back(monkeypatch, enabled):
    transformer = _TinyAudioTransformer().eval()
    runner = GraphedForward(LTX2AudioGraphForward(transformer), device=torch.device("cuda"), enabled=enabled)
    runner.module.compile_warmup_pending = True
    restore = Mock()
    runner.module.restore_eager = restore
    clone = Mock(side_effect=torch.OutOfMemoryError("warmup clone failed"))
    monkeypatch.setattr("vllm_omni.diffusion.models.ltx2.ltx2_audio_runtime.clone_static", clone)
    inputs = _cuda_inputs()
    inputs.pop("audio_attention_mask")
    inputs["audio_static_conditioning"] = None
    with torch.inference_mode():
        expected = LTXAudioRuntime._run_audio_transformer(SimpleNamespace(transformer=transformer), **inputs)
        pipeline = SimpleNamespace(transformer=transformer, _denoise_graph_runner=runner)
        actual = LTXAudioRuntime._run_audio_transformer(pipeline, **inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not runner.enabled
    assert clone.call_count == restore.call_count == int(enabled)
    assert runner.eager_calls == 1

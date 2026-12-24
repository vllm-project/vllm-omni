# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check what the LongCat pipeline actually passes to the sampler without loading weights."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torchaudio.functional import resample

from vllm_omni.diffusion.models.longcat_audiodit2 import pipeline_longcat_audiodit2 as longcat
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> longcat.LongCatAudioDiT2Pipeline:
    monkeypatch.setattr(longcat, "get_local_device", lambda: torch.device("cpu"))
    config = Mock(model="unused", dtype=torch.float32)
    config.parallel_config.world_size = 1
    pipeline = longcat.LongCatAudioDiT2Pipeline(od_config=config)
    pipeline.tokenizer = Mock()
    pipeline.model = Mock()
    pipeline.model.config.hparams = {"sampling_rate": 24000}
    pipeline.model.synthesize.return_value = SimpleNamespace(waveform=torch.ones(100))
    return pipeline


def test_omitted_seed_uses_request_seed(pipeline: longcat.LongCatAudioDiT2Pipeline) -> None:
    with patch("vllm_omni.diffusion.request.random.randint", side_effect=[23, 41]):
        requests = [
            OmniDiffusionRequest(prompt="Hello", sampling_params=OmniDiffusionSamplingParams(), request_id=str(i))
            for i in range(2)
        ]
    pipeline(DiffusionRequestBatch(requests=requests))
    assert [call.kwargs["seed"] for call in pipeline.model.synthesize.call_args_list] == [23, 41]


def test_generator_supplies_seed(pipeline: longcat.LongCatAudioDiT2Pipeline) -> None:
    params = OmniDiffusionSamplingParams(generator=torch.Generator().manual_seed(37))
    request = OmniDiffusionRequest(prompt="Hello", sampling_params=params, request_id="generator")
    pipeline(DiffusionRequestBatch(requests=[request]))
    assert pipeline.model.synthesize.call_args.kwargs["seed"] == 37


@pytest.mark.parametrize("source_rate", [16000, 24000])
def test_reference_and_seed_are_request_local(pipeline: longcat.LongCatAudioDiT2Pipeline, source_rate: int) -> None:
    samples = torch.linspace(-1, 1, source_rate // 10)
    prompt = {"input": "Hello", "ref_audio": (samples.numpy(), source_rate), "ref_text": "Reference"}
    clone = OmniDiffusionRequest(prompt=prompt, sampling_params=OmniDiffusionSamplingParams(seed=0), request_id="clone")
    plain = OmniDiffusionRequest(
        prompt="Hello", sampling_params=OmniDiffusionSamplingParams(seed=17), request_id="plain"
    )
    pipeline(DiffusionRequestBatch(requests=[clone, plain]))

    first, second = pipeline.model.synthesize.call_args_list
    expected = resample(samples, source_rate, 24000) if source_rate != 24000 else samples
    torch.testing.assert_close(first.kwargs["prompt_audio"], expected)
    assert first.kwargs["prompt_text"] == "Reference"
    assert first.kwargs["seed"] == 0
    assert second.kwargs["prompt_audio"] is None
    assert second.kwargs["prompt_text"] is None
    assert second.kwargs["seed"] == 17

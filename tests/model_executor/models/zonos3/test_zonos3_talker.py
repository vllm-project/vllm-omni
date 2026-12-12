# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_omni.model_executor.models.zonos3.sampling import CONTINUE_TOKEN, NUM_CODEBOOKS, PAD, RequestAudio
from vllm_omni.model_executor.models.zonos3.zonos3_talker import Zonos3Sampler, _check_supported_config
from vllm_omni.worker_v2.omni_sampler import OmniSamplingOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _Batch:
    req_ids: list[str]
    num_reqs: int
    num_draft_tokens: int
    logits_indices: torch.Tensor
    query_start_loc_np: np.ndarray
    num_computed_tokens_np: np.ndarray
    prefill_len_np: np.ndarray
    cu_num_logits_np: np.ndarray


def _sampler(requests: dict[str, RequestAudio]) -> Zonos3Sampler:
    logits = torch.zeros(2, NUM_CODEBOOKS, PAD + 1)
    logits[..., 1] = 1.0
    model = SimpleNamespace(
        arch=SimpleNamespace(n_codebooks=NUM_CODEBOOKS),
        requests=requests,
        audio_codebook_logits=lambda hidden: logits,
    )
    sampler = object.__new__(Zonos3Sampler)
    sampler.model = model
    return sampler


def _batch(req_ids: list[str]) -> _Batch:
    count = len(req_ids)
    return _Batch(
        req_ids=req_ids,
        num_reqs=count,
        num_draft_tokens=0,
        logits_indices=torch.arange(count),
        query_start_loc_np=np.arange(count + 1),
        num_computed_tokens_np=np.zeros(count, dtype=np.int64),
        prefill_len_np=np.ones(count, dtype=np.int64),
        cu_num_logits_np=np.arange(count + 1),
    )


def test_sample_step_skips_a_request_without_state():
    live = RequestAudio(SamplingParams(temperature=0.0, seed=1), has_audio_prefix=True)
    sampler = _sampler({"live": live})

    output = sampler.sample_step(torch.zeros(2, 4), _batch(["gone", "live"]), None, None, None)

    assert isinstance(output, OmniSamplingOutput)
    assert output.num_sampled.tolist() == [1, 1]
    codes = output.multimodal_outputs["codes"]["audio"]
    assert codes[0].shape == (0, NUM_CODEBOOKS)
    assert codes[1].shape == (1, NUM_CODEBOOKS)
    assert live.generated == 1


def test_sample_step_continues_until_the_eoa_countdown_finishes():
    state = RequestAudio(SamplingParams(temperature=0.0, seed=1), has_audio_prefix=True)
    sampler = _sampler({"req": state})

    output = sampler.sample_step(torch.zeros(1, 4), _batch(["req"]), None, None, None)

    assert output.sampler_output.sampled_token_ids.tolist() == [[CONTINUE_TOKEN]]
    assert state.last_row.tolist() == [1] * NUM_CODEBOOKS


def _config(**overrides):
    values = {"async": False, "prefix": False, "tp": 1, "pp": 1, "ep": False} | overrides
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=values["tp"],
            pipeline_parallel_size=values["pp"],
            enable_expert_parallel=values["ep"],
        ),
        scheduler_config=SimpleNamespace(async_scheduling=values["async"]),
        cache_config=SimpleNamespace(enable_prefix_caching=values["prefix"]),
    )


def test_supported_config_passes():
    _check_supported_config(_config())


@pytest.mark.parametrize(
    "overrides, name",
    [
        ({"async": True}, "async_scheduling"),
        ({"prefix": True}, "enable_prefix_caching"),
        ({"tp": 2}, "tensor/pipeline/expert parallelism"),
        ({"ep": True}, "tensor/pipeline/expert parallelism"),
    ],
)
def test_unsupported_config_fails_fast(overrides, name):
    with pytest.raises(ValueError, match=name):
        _check_supported_config(_config(**overrides))

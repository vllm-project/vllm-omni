# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from vllm import SamplingParams

from vllm_omni.model_executor.models.zonos3.model_state import Zonos3ModelState
from vllm_omni.model_executor.models.zonos3.sampling import CONTINUE_TOKEN, NUM_CODEBOOKS, PAD, RequestAudio
from vllm_omni.model_executor.models.zonos3.zonos3_talker import (
    Zonos3Sampler,
    Zonos3TalkerForConditionalGeneration,
    _check_supported_config,
)
from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState
from vllm_omni.worker.omni_sampler import OmniSamplingOutput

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
    live = RequestAudio(SamplingParams(temperature=0.0, seed=1), primer_frames=NUM_CODEBOOKS)
    sampler = _sampler({"live": live})

    output = sampler.sample_step(torch.zeros(2, 4), _batch(["gone", "live"]), None, None, None)

    assert isinstance(output, OmniSamplingOutput)
    assert output.num_sampled.tolist() == [1, 1]
    codes = output.multimodal_outputs["codes"]["audio"]
    assert codes[0].shape == (0, NUM_CODEBOOKS)
    assert codes[1].shape == (1, NUM_CODEBOOKS)
    assert live.generated == 1


def test_sample_step_continues_until_the_eoa_countdown_finishes():
    state = RequestAudio(SamplingParams(temperature=0.0, seed=1), primer_frames=NUM_CODEBOOKS)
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


def _talker() -> Zonos3TalkerForConditionalGeneration:
    model = object.__new__(Zonos3TalkerForConditionalGeneration)
    nn.Module.__init__(model)
    model.arch = SimpleNamespace(dim=4, text_vocab=100)
    model.multi_output = nn.Linear(4, 1)
    model.requests = {}
    model.embed_input_ids = lambda input_ids: torch.zeros(len(input_ids), 4)
    model.embed_rows = lambda rows, info=None, offset=0: rows[:, :1].float().expand(-1, 4)
    model.prepare_runner_inputs(req_ids=[], query_start_loc=[0], num_computed_tokens=[])
    return model


def _info(req_id: str, codes: list[int]) -> dict:
    return {
        "req_id": req_id,
        "frame_ids": [[code] * (NUM_CODEBOOKS + 1) for code in codes],
        "sampling_params": SamplingParams(temperature=0.0, seed=1),
        "silence_prefill_frames": 3,
    }


def _embed(model, req_ids, starts, offsets, infos) -> list[float]:
    model.prepare_runner_inputs(req_ids=req_ids, query_start_loc=starts, num_computed_tokens=offsets)
    return model._request_embeddings(torch.zeros(starts[-1], dtype=torch.long), infos)[:, 0].tolist()


def test_single_token_prefill_reads_the_prompt_frame():
    assert _embed(_talker(), ["a"], [0, 1], [0], [_info("a", [5])]) == [5]


def test_prefill_passes_the_primer_length_to_the_sampler():
    model = _talker()

    _embed(model, ["a"], [0, 1], [0], [_info("a", [5]) | {"silence_prefill_frames": 2}])

    assert model.requests["a"].primer_frames == 2


def test_chunked_prefill_with_a_one_token_last_chunk():
    model, infos = _talker(), [_info("a", [5, 6, 7])]

    assert _embed(model, ["a"], [0, 2], [0], infos) == [5, 6]
    assert _embed(model, ["a"], [0, 1], [2], infos) == [7]


def test_mixed_prefill_and_decode_batch():
    model, infos = _talker(), [_info("decode", [5]), _info("prefill", [6, 7])]
    state = RequestAudio(infos[0]["sampling_params"], primer_frames=NUM_CODEBOOKS)
    state.last_row = torch.full((NUM_CODEBOOKS,), 9)
    model.requests["decode"] = state

    assert _embed(model, ["decode", "prefill"], [0, 1, 3], [4, 0], infos) == [9, 6, 7]


@pytest.mark.parametrize("second", [None, {}, _info("other", [6])], ids=["short", "empty", "mismatched"])
def test_request_without_matching_metadata_raises(second):
    infos = [_info("a", [5])] + ([] if second is None else [second])

    with pytest.raises(RuntimeError, match="no metadata for request b"):
        _embed(_talker(), ["a", "b"], [0, 1, 2], [0, 0], infos)


def test_warmup_request_needs_no_metadata():
    assert _embed(_talker(), ["_warmup_0_"], [0, 2], [0], []) == [0, 0]


@pytest.mark.parametrize("method", ["prepare_inputs", "prepare_dummy_inputs"])
def test_dummy_run_after_a_real_batch_ignores_old_request_ids(monkeypatch, method):
    monkeypatch.setattr(OmniMambaHybridModelState, method, lambda *args: {})
    model = _talker()
    model.prepare_runner_inputs(req_ids=["a"], query_start_loc=[0, 1], num_computed_tokens=[0])
    state = object.__new__(Zonos3ModelState)
    state.model = model

    if method == "prepare_inputs":
        batch = SimpleNamespace(
            req_ids=["dummy"], num_reqs=1, query_start_loc_np=np.arange(2), num_computed_tokens_np=np.zeros(1)
        )
        state.prepare_inputs(batch, SimpleNamespace(req_id_to_index={"a": 0}))
        infos = [_info("a", [5])]
    else:
        state.prepare_dummy_inputs(1, 1)
        infos = [{}]

    assert model._request_embeddings(torch.zeros(1, dtype=torch.long), infos)[:, 0].tolist() == [0]


def test_finished_request_drops_its_audio_state(monkeypatch):
    monkeypatch.setattr(OmniMambaHybridModelState, "on_requests_finished", lambda *args: None)
    model = _talker()
    model.requests = {"done": object(), "live": object()}
    state = object.__new__(Zonos3ModelState)
    state.model = model

    state.on_requests_finished({"done", "unknown"})

    assert list(model.requests) == ["live"]

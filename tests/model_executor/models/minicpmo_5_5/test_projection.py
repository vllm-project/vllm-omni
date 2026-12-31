# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 decision projection and full-head fallback."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import sampling
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.projection import ListenSpeakSampler, project_pair
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.cpu, pytest.mark.core_model]
SAMPLER = UnitSampler(2, 3, 4, 5, (), frozenset())


def test_ada_bf16_rounding_needs_full_head():
    """OpenBMB 360ce87c, seed 13382, batch [2,2048], row 1. Freeze scores, independent of device GEMM."""
    options = DuplexOptions()
    full = torch.tensor([0.19140625, -0.65625], dtype=torch.bfloat16)
    pair = torch.tensor([0.189453125, -0.65625], dtype=torch.bfloat16)
    assert SAMPLER.binary_decision(full, options) == SAMPLER.listen
    assert SAMPLER.binary_decision(pair, options) == SAMPLER.speak
    weight = torch.stack([pair, full], dim=1)
    assert project_pair(torch.eye(2, dtype=torch.bfloat16), weight, 0, [0.3, 0.3]) is None


def test_strict_threshold_and_batch_fallback():
    options = DuplexOptions(ls_speak_threshold=0.5)
    hidden = torch.eye(3, dtype=torch.bfloat16)
    weight = torch.zeros(6, 3, dtype=hidden.dtype)
    weight[3] = torch.tensor([-1, 1, 0])
    scores = hidden @ weight.T
    assert [SAMPLER.decision(x, options, [], None) for x in scores] == [2, 3, 2]
    pair = project_pair(hidden[:2], weight, 2, [0.5, 0.5])
    assert pair is not None
    device_pair, host_pair = pair
    torch.testing.assert_close(device_pair, scores[:2, 2:4])
    torch.testing.assert_close(host_pair, device_pair.float().cpu())
    assert project_pair(hidden, weight, 2, [0.5] * 3) is None
    weight[3, 0] = 0.001
    assert project_pair(hidden[:1], weight, 2, [0.5]) is None
    weight[3, 0] = torch.nan
    assert project_pair(hidden[:1], weight, 2, [0.5]) is None


def test_cancelling_dot_products_retry_the_full_batch():
    hidden = torch.ones(2, 2048, dtype=torch.bfloat16)
    weight = torch.zeros_like(hidden)
    weight[1, 0] = 0.125
    assert project_pair(hidden, weight, 0, [0.5, 0.5]) is not None
    weight[1, 1:3] = torch.tensor([256, -256])
    assert project_pair(hidden, weight, 0, [0.5, 0.5]) is None


@pytest.fixture
def binary_batch():
    sp = SimpleNamespace(logprobs=None, prompt_logprobs=None, seed=None, temperature=0.0, top_k=1, top_p=1.0)
    data = dict(data_plane=True, session_id="s", payload={"is_speech": True}, seq=1)
    head = SimpleNamespace(
        tp_size=1, quant_method=UnquantizedEmbeddingMethod(), weight=torch.eye(6, dtype=torch.bfloat16)
    )
    processor = SimpleNamespace(scale=1.0, soft_cap=None, logits_as_input=False, head_dtype=None, org_vocab_size=6)
    state = SimpleNamespace(
        tools_enabled=False, current_turn_ended=True, pending_speech_context=False, options=DuplexOptions()
    )
    model = SimpleNamespace(
        _mrv2_sampling_infos={"r": {"duplex": data, "sampling_params": sp}},
        _minicpmo45_duplex_data_plane_helper=SimpleNamespace(sessions={"s": state}),
        unit_sampler=SAMPLER,
        lm_head=head,
        thinker=SimpleNamespace(language_model=SimpleNamespace(logits_processor=processor)),
    )
    sampler = ListenSpeakSampler(SimpleNamespace(req_states=SimpleNamespace(prompt_len=SimpleNamespace(np=[3]))), model)
    batch = SimpleNamespace(
        num_reqs=1,
        req_ids=["r"],
        has_prefill=True,
        is_prefilling_np=np.array([True]),
        idx_mapping_np=[0],
        logits_indices=torch.tensor([2]),
        num_computed_tokens_np=[0],
        num_computed_prefill_tokens_np=[0],
        num_scheduled_tokens=[3],
        prefill_len_np=[3],
    )
    return sampler, batch, state, sp, data, head


@pytest.mark.parametrize("threshold", [0.0, 1e-8, 1 - 2**-23, 1.0])
def test_extreme_threshold_uses_full_head(binary_batch, threshold):
    sampler, batch, state, _, _, head = binary_batch
    state.options = DuplexOptions(ls_speak_threshold=threshold)
    if threshold == 1 - 2**-23:
        lower = torch.tensor([0, 16.625], dtype=torch.bfloat16)
        higher = torch.tensor([0, 16.75], dtype=torch.bfloat16)
        assert SAMPLER.binary_decision(lower, state.options) == SAMPLER.listen
        assert SAMPLER.binary_decision(higher, state.options) == SAMPLER.speak
    hidden = head.weight.clone()
    hidden[2, 2:4] = torch.tensor([0, 16.75])
    assert sampler.try_sample_hidden(hidden, batch) is None


@pytest.mark.parametrize(
    "near,fixed", [(False, None), (True, None), (False, "first"), (False, "last"), (False, "both"), (True, "last")]
)
def test_sampler_dispatch_and_session_history(binary_batch, monkeypatch, near, fixed):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex import projection

    pytest.importorskip("vllm.model_executor.models.minicpmo5_5", exc_type=ModuleNotFoundError)
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration as Thinker

    stub, batch, state, params, duplex, head = binary_batch
    model = Thinker.__new__(Thinker)
    torch.nn.Module.__init__(model)
    model.thinker = stub.model.thinker
    model.thinker.language_model.lm_head = head
    model._mrv2_sampling_infos = stub.model._mrv2_sampling_infos
    model._minicpmo45_duplex_data_plane_helper = stub.model._minicpmo45_duplex_data_plane_helper
    model._minicpmo45_native_duplex_token_ids_cache = dict(
        unit_token_id=13, listen_token_id=2, speak_token_id=3, chunk_eos_token_id=4, turn_eos_token_id=5
    )
    model.unit_sampler = SAMPLER
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex", masked_token_ids=None),
        additional_config={},
        parallel_config=SimpleNamespace(world_size=1),
        speculative_config=None,
        lora_config=None,
    )
    state.keep_listen_this_step = False
    state.options = DuplexOptions(ls_speak_threshold=0.5)
    duplex["payload"] = {"is_speech": False}
    state.pending_speech_context = True
    other = SimpleNamespace(**vars(state))
    other.options = DuplexOptions(ls_speak_threshold=0.8)
    model._minicpmo45_duplex_data_plane_helper.sessions["s2"] = other
    model._mrv2_sampling_infos["r2"] = dict(duplex=dict(duplex, session_id="s2"), sampling_params=params)
    stub.req_states.prompt_len.np = [2, 3]
    stub.req_states.prefill_len = SimpleNamespace(gpu=torch.tensor([2, 3]))
    batch.num_draft_tokens = 0
    batch.num_reqs = 2
    batch.req_ids = ["r", "r2"]
    batch.is_prefilling_np = np.array([True, True])
    batch.idx_mapping_np = [1, 0]
    batch.idx_mapping = torch.tensor([1, 0])
    batch.seq_lens = torch.tensor([3, 2])
    batch.cu_num_logits = torch.tensor([0, 1, 2])
    batch.num_computed_tokens_np = batch.num_computed_prefill_tokens_np = [0, 0]
    batch.num_scheduled_tokens = batch.prefill_len_np = [3, 2]
    batch.logits_indices = torch.tensor([2, 4])
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    assert not isinstance(model.mrv2_custom_sampler(stub.base_sampler)[0], ListenSpeakSampler)
    model.vllm_config.additional_config["minicpmo_duplex_ls_projection"] = True
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: False)
    assert not isinstance(model.mrv2_custom_sampler(stub.base_sampler)[0], ListenSpeakSampler)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    sampler, _ = model.mrv2_custom_sampler(stub.base_sampler)
    assert isinstance(sampler, ListenSpeakSampler)
    if fixed in ("first", "both"):
        duplex["payload"] = {"force_listen": True}
        state.options = DuplexOptions(ls_decision_mode="binary_sample")
    if fixed in ("last", "both"):
        other.current_turn_ended = False
        other.options = DuplexOptions(ls_speak_threshold=1.0)
    projected = []
    project = projection.project_pair

    def track(hidden, weight, listen, thresholds):
        projected.append(thresholds)
        return project(hidden, weight, listen, thresholds)

    monkeypatch.setattr(projection, "project_pair", track)
    full_calls = []

    def standard(hidden, batch, grammar):
        full_calls.append(True)
        scores = hidden[batch.logits_indices] @ head.weight.T
        output = sampler(scores, batch)
        return output, output.num_sampled, output.num_rejected

    def counts(sampled, seq, cu, mapping, prefill):
        assert cu.tolist() == [0, 1, 2]
        assert torch.equal(seq, prefill[mapping])
        return sampled, torch.zeros_like(sampled)

    monkeypatch.setattr(sampling, "get_num_sampled_and_rejected", counts)
    hidden = head.weight.clone()
    hidden[2, 3] = 1 if near else 3
    hidden[4, 3] = 1
    output = sampler.sample_step(hidden, batch, sampler.req_states, None, standard)
    assert len(full_calls) == int(near)
    expected = {None: [[0.5, 0.8]], "first": [[0.8]], "last": [[0.5]], "both": []}
    assert projected == expected[fixed]
    token = SAMPLER.listen if near or fixed in ("first", "both") else SAMPLER.speak
    second = SAMPLER.speak if fixed in ("last", "both") else SAMPLER.listen
    assert output.sampler_output.sampled_token_ids.tolist() == [[token], [second]]
    assert output.num_sampled.tolist() == [1, 1]
    assert output.num_rejected.tolist() == [0, 0]
    assert other.current_turn_ended == (second == SAMPLER.listen)
    assert state.current_turn_ended == (token == SAMPLER.listen)
    assert not output.include_hidden_states
    assert output.finalize_multimodal({}, [1, 1]) == {"duplex_speech_yield": [0, 0]}
    sampler._commit_history()
    assert sampler._histories["r"] == ((1, 3, 1), [token])
    assert sampler._histories["r2"] == ((0, 2, 1), [second])


@pytest.mark.parametrize(
    "case",
    [
        "partial",
        "decode",
        "tools",
        "mixed",
        "capture",
        "logprobs",
        "sample",
        "forced_logprobs",
        "quiet_capture",
        "busy_tools",
        "sharded",
        "quantized",
        "scaled",
    ],
)
def test_ineligible_batch_does_not_advance_the_policy(case, binary_batch):
    sampler, batch, state, sp, data, head = binary_batch
    if case == "partial":
        batch.prefill_len_np = [4]
    elif case == "decode":
        batch.num_computed_tokens_np = [1]
    elif case == "tools":
        state.tools_enabled = True
    elif case == "mixed":
        batch.req_ids.append("ordinary")
        batch.num_reqs = 2
        batch.logits_indices = torch.tensor([2, 3])
    elif case == "capture":
        data["action_capture"] = {"enabled": True}
    elif case == "logprobs":
        sp.logprobs = 1
    elif case == "sample":
        state.options = DuplexOptions(ls_decision_mode="binary_sample")
    elif case == "forced_logprobs":
        data["payload"]["force_listen"] = True
        sp.prompt_logprobs = 1
    elif case == "quiet_capture":
        data["payload"]["is_speech"] = False
        data["action_capture"] = {"enabled": True}
    elif case == "busy_tools":
        state.current_turn_ended = False
        state.tools_enabled = True
    elif case == "sharded":
        head.tp_size = 2
    elif case == "quantized":
        head.quant_method = object()
    else:
        sampler.model.thinker.language_model.logits_processor.scale = 0.2
    batch.num_draft_tokens = 0
    state.keep_listen_this_step = False
    standard_calls = []

    def standard(hidden, batch, grammar):
        standard_calls.append(hidden)
        return None, None, None

    sampler.sample_step(head.weight, batch, sampler.req_states, None, standard)
    assert len(standard_calls) == 1 and standard_calls[0] is head.weight
    assert not sampler._histories
    assert not sampler.generators


@pytest.mark.parametrize(
    "attr,value",
    [
        ("quant_method", object()),
        ("bias", object()),
        ("weight", torch.eye(6)),
        ("head_dtype", torch.float32),
        ("scale", 2),
        ("soft_cap", 1.0),
        ("logits_as_input", True),
        ("speak", 4),
    ],
)
def test_static_incompatibility_keeps_stock_sampler(binary_batch, monkeypatch, attr, value):
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5", exc_type=ModuleNotFoundError)
    from vllm_omni.model_executor.models.minicpmo_5_5 import thinker

    stub, _, _, _, _, head = binary_batch
    model = stub.model
    model.model_stage = "llm"
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(session_mode="duplex", masked_token_ids=None),
        additional_config={"minicpmo_duplex_ls_projection": True},
        parallel_config=SimpleNamespace(world_size=1),
        speculative_config=None,
        lora_config=None,
    )
    if attr == "speak":
        model.unit_sampler = SimpleNamespace(listen=2, speak=value)
    else:
        target = head if attr in ("quant_method", "bias", "weight") else model.thinker.language_model.logits_processor
        setattr(target, attr, value)
    warnings: list[str] = []
    monkeypatch.setattr(thinker.logger, "warning_once", warnings.append)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    cls = thinker.MiniCPMO55OmniForConditionalGeneration
    obj = cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    obj.vllm_config = model.vllm_config
    obj.thinker = model.thinker
    obj.thinker.language_model.lm_head = head
    obj.unit_sampler = model.unit_sampler
    sampler, _ = obj.mrv2_custom_sampler(stub.base_sampler)
    assert type(sampler) is sampling.MiniCPMO45DuplexSampler
    assert len(warnings) == 1 and "disabled" in warnings[0]

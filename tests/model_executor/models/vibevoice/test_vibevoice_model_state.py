# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the MRv2 preprocess/sample/output boundary with CPU tensors and no weights."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.model_executor.models.vibevoice.stateful import VibeVoiceStatefulInference
from vllm_omni.model_executor.models.vibevoice.vibevoice import (
    VibeVoiceAudioTokenDecodeOutput,
    VibeVoiceForConditionalGeneration,
)
from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def state(mocker):
    model = VibeVoiceForConditionalGeneration.__new__(VibeVoiceForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.inference = VibeVoiceStatefulInference(
        model=mocker.Mock(), negative_kv=mocker.Mock(), audio_bos_token_id=1, audio_token_id=3
    )
    mocker.patch.object(model, "embed_input_ids", side_effect=lambda ids: torch.zeros(len(ids), 4))
    model.lm_head = None
    model.logits_processor = lambda _, hidden: hidden

    def init_default(self, config, model, encoder_cache, device):
        self.vllm_config = config
        self.model_config = config.model_config
        self.scheduler_config = config.scheduler_config
        self.model = model
        self.device = device
        self.max_num_reqs, self.max_num_tokens = 2, 8
        self.dtype = torch.float32
        self.supports_mm_inputs = True
        self.encoder_runner = SimpleNamespace(inputs_embeds=torch.ones(8, 4))

    mocker.patch.object(DefaultModelState, "__init__", init_default)
    config = SimpleNamespace(model_config=SimpleNamespace(), scheduler_config=SimpleNamespace(max_num_seqs=2))
    return model.create_omni_model_state(config, object(), torch.device("cpu"))


def _step(state, slots, computed, prompt_lens, sampled_ids, counts):
    # One scheduled token per row; prompt_lens and computed are indexed by request slot.
    n = len(slots)
    batch = SimpleNamespace(
        idx_mapping_np=np.array(slots),
        req_ids=[state.intermediate_buffer.buffers[i]["req_id"] for i in slots] + ["_trailing_pad"],
        num_reqs=n,
        num_draft_tokens=0,
        num_scheduled_tokens=np.ones(n, dtype=int),
        query_start_loc_np=np.arange(n + 1),
        input_ids=torch.ones(n, dtype=torch.long),
    )
    reqs = SimpleNamespace(prompt_len=np.array(prompt_lens), num_computed_tokens_np=np.array(computed))
    embeddings = state.encoder_runner.inputs_embeds[:n]
    embeddings.fill_(7)
    state.run_preprocess(batch, {"input_ids": batch.input_ids, "inputs_embeds": embeddings}, reqs)
    hidden = torch.zeros(n, 4)

    def sample(h, batch, grammar):
        state.compute_sample_logits(h)
        counts_t = torch.tensor(counts)
        output = SamplerOutput(
            sampled_token_ids=torch.tensor(sampled_ids)[:, None],
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=counts_t,
            num_rejected=torch.zeros_like(counts_t),
        )
        return output, counts_t, torch.zeros_like(counts_t)

    sampler, _ = state.custom_sampler(None)
    out = sampler.sample_step(hidden, batch, reqs, None, sample)
    return embeddings, out, batch


def test_sparse_audio_at_length_cap_and_request_reorder(state):
    inf = state.model.inference
    kv = inf._negative_kv
    inf._model.config.audio_config.hidden_size = 2
    kv.forward_step.side_effect = lambda ids, emb: emb
    inf._model.decode_audio_tokens.return_value = VibeVoiceAudioTokenDecodeOutput(
        next_embeddings=torch.full((1, 4), 9.0),
        audio=torch.zeros(1, 3200),
        acoustic_caches=[object()],
        semantic_caches=[object()],
    )
    for i, name in enumerate(("a", "b")):
        state.intermediate_buffer.buffers[i] = {"req_id": name}
    assert state.preprocess_keeps_mm_inputs
    emb, out, batch = _step(state, [0, 1], [0, 0], [2, 1], [3, 3], [0, 1])
    torch.testing.assert_close(emb, torch.full((2, 4), 7.0))  # native reference embeddings survived
    kv.forward_step.assert_called_once()
    assert kv.forward_step.call_args.args[0] == ["b"]
    assert out.owns_multimodal_outputs and not out.include_hidden_states
    empty, final = OmniARModelRunner._build_pooler_output_from_cpu(
        None, out.multimodal_outputs, batch.query_start_loc_np, batch.num_scheduled_tokens, 2, req_ids=batch.req_ids
    )
    assert empty == {}
    assert final["model_outputs"].shape == (3200,) and final["model_outputs"].dtype == torch.float32
    assert int(final["sr"]) == 24000
    assert not inf.has_rows
    cache = inf._states["b"].acoustic_cache
    emb, out, _ = _step(state, [1, 0], [1, 1], [2, 1], [1, 3], [1, 1])
    torch.testing.assert_close(emb[:, 0], torch.tensor([9.0, 7.0]))
    kv.reset_segment.assert_called_once_with("b")
    assert inf._states["b"].acoustic_cache is cache
    assert out.multimodal_outputs["meta"]["req_id"] == ["a"]  # one-token prefill tail
    state.remove_request(0)
    state.on_requests_finished({"b"})
    assert not inf._states
    assert {c.args[0] for c in kv.release.call_args_list} == {"a", "b"}
    state.intermediate_buffer.buffers[0] = {"req_id": "new"}
    _step(state, [0], [0], [1], [1], [1])
    assert set(inf._states) == {"new"}


def test_warmup_and_unsupported_modes(state, mocker):
    state.intermediate_buffer.buffers[0] = {"req_id": "_warmup_0"}
    _, out, batch = _step(state, [0], [0], [1], [3], [1])
    assert out.multimodal_outputs is None
    state.model.inference._negative_kv.acquire.assert_not_called()
    with pytest.raises(RuntimeError, match="preempt"):
        state.on_request_preempted("a", 0)
    batch.req_ids = ["a"]
    state.model.inference.add_row("a", num_computed=0, num_scheduled=1, prompt_len=1, input_embeds=torch.ones(1, 4))
    sampler, _ = state.custom_sampler(None)
    for grammar, batch.num_draft_tokens in ((object(), 0), (None, 1)):
        with pytest.raises(ValueError):
            sampler.sample_step(None, batch, None, grammar, mocker.Mock())

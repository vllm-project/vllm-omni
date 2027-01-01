# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import talker_backbone
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import MiniCPMO45OmniTTSForConditionalGeneration
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.platforms import current_omni_platform
from vllm_omni.worker import talker_multiframe

from .test_talker_kstep_feedback import _cuda_prepare_stub

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("enforce_eager", "mrv2", "mode", "extra", "expected"),
    [
        (True, True, "duplex", {}, False),
        (False, True, "duplex", {}, False),
        (False, True, "duplex", {"talker_mixed_prefill": True}, False),
        (False, True, "duplex", {"talker_prefill_graphs": False}, False),
        (False, True, "duplex", {"talker_prefill_graphs": True}, True),
        (False, True, "duplex", {"talker_prefill_graphs": True, "talker_mixed_prefill": True}, True),
        (True, True, "duplex", {"talker_prefill_graphs": True}, False),
        (False, False, "duplex", {"talker_prefill_graphs": True}, False),
        (False, True, "turn", {"talker_prefill_graphs": True}, False),
    ],
)
def test_decoder_graph_owners_respect_stage_config(monkeypatch, enforce_eager, mrv2, mode, extra, expected):
    hf_config = SimpleNamespace(duplex_talker_backbone_graph=True)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf_config,
            enforce_eager=enforce_eager,
            use_v2_model_runner=mrv2,
            session_mode=mode,
            max_model_len=4096,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=16),
        additional_config=extra,
    )
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(MiniCPMO45OmniTTSForConditionalGeneration, "_init_native_talker", lambda self, prefix: None)
    model = MiniCPMO45OmniTTSForConditionalGeneration(vllm_config=config)
    assert model._enforce_eager is enforce_eager
    assert isinstance(model._native_backbone_graphs, talker_backbone.NativeTalkerGraphs) is (not enforce_eager)
    if expected:
        from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import PrefillGraphs

        assert isinstance(model._prompt_graphs, PrefillGraphs)
        assert model._prompt_graphs.talker and model._prompt_graphs.max_model_len == 4096
    else:
        assert model._prompt_graphs is None


@pytest.mark.parametrize(
    "native,drain,eligible,fallback",
    [(True, True, True, True), (True, False, True, False), (False, True, True, False), (True, True, False, False)],
)
@pytest.mark.parametrize("enforce_eager", [True, False])
def test_decoder_graph_only_arms_on_declined_native_blocks(native, drain, eligible, fallback, enforce_eager):
    model, states, _ = _cuda_prepare_stub()
    model._enforce_eager = enforce_eager
    owner = model._native_backbone_graphs = talker_backbone.NativeTalkerGraphs()
    model.config = SimpleNamespace(duplex_talker_nonterminal_graph=True)
    states["a"].update(min_tokens=8, max_tokens=9, turn_end_drain=drain)
    # The preparation decision uses device allocation only for the sampling workspace.
    hidden = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), dtype=torch.float32)
    workspace = MiniCPMO45OmniTTSForConditionalGeneration.prepare_cuda_kstep(
        model,
        hidden,
        2,
        model_intermediate_buffer=[{"request_id": "a", "native_duplex": native, "duplex": {"epoch": 0, "turn_id": 1}}],
        request_sample_eligible=[eligible],
        request_token_spans=[(0, 1)],
    )
    assert (workspace is not None) is (not enforce_eager and native and not drain and eligible)
    assert (owner.pending is hidden) is (not enforce_eager and fallback)


def test_decoder_graph_snapshot_oom_disables_only_the_bound_view(monkeypatch, mocker):
    owner = talker_backbone.NativeTalkerGraphs()
    inputs, positions = torch.ones(1, 3), torch.zeros(1)
    context = SimpleNamespace(attn_metadata={})
    snapshot = mocker.Mock(side_effect=torch.OutOfMemoryError("KV snapshot"))
    bucket = talker_backbone._BackboneBucket(inputs, context.attn_metadata, SimpleNamespace(snapshot=snapshot))
    owner.current = bucket
    monkeypatch.setattr(talker_backbone, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    model = mocker.Mock()

    assert owner.forward(model, positions, inputs) is None
    assert bucket.failed
    assert owner.forward(model, positions, inputs) is None
    snapshot.assert_called_once_with()
    model.assert_not_called()


@pytest.mark.parametrize("fail_call", [1, 2], ids=["warmup", "capture"])
def test_decoder_graph_failure_restores_written_kv_and_preserves_other_views(monkeypatch, mocker, fail_call):
    owner = talker_backbone.NativeTalkerGraphs()
    inputs, positions = torch.ones(1, 3), torch.zeros(1)
    original_inputs = inputs.clone()
    cache = torch.arange(8, dtype=torch.float32).reshape(1, 1, 2, 4)
    original = cache.clone()
    context = SimpleNamespace(attn_metadata={})
    monkeypatch.setattr(talker_backbone, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", mocker.Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", mocker.Mock())

    def view(embeddings, slot):
        transaction = talker_backbone.FlashAttentionKVTransaction({"layer": cache}, {"layer": torch.tensor([slot])})
        return talker_backbone._BackboneBucket(embeddings, context.attn_metadata, transaction)

    bucket = owner.current = view(inputs, 0)
    calls = 0

    def failing_forward(**kwargs):
        nonlocal calls
        calls += 1
        torch.testing.assert_close(cache, original)
        torch.testing.assert_close(kwargs["inputs_embeds"], original_inputs)
        kwargs["inputs_embeds"].add_(1)
        cache[:, :, 0].fill_(42)
        if calls == fail_call:
            raise RuntimeError("injected forward failure")
        return inputs

    assert owner.forward(failing_forward, positions, inputs) is None
    assert bucket.failed and calls == fail_call
    torch.testing.assert_close(cache, original)
    torch.testing.assert_close(inputs, original_inputs)
    assert owner.forward(failing_forward, positions, inputs) is None
    assert calls == fail_call

    other = owner.current = view(inputs.clone(), 1)
    assert owner.forward(lambda **kwargs: other.embeddings, positions, other.embeddings) is other.embeddings
    assert not other.failed
    other.graph.replay.assert_called_once_with()


def test_decoder_graph_replay_keeps_previous_frame_hidden_and_checks_bound_view(monkeypatch):
    owner = talker_backbone.NativeTalkerGraphs()
    inputs, positions, output = torch.ones(1, 3), torch.zeros(1), torch.zeros(1, 3)
    context = SimpleNamespace(attn_metadata={})
    graph = SimpleNamespace(replay=lambda: output.add_(1))
    owner.current = SimpleNamespace(
        embeddings=inputs, failed=False, positions=positions, metadata=context.attn_metadata, graph=graph, output=output
    )
    monkeypatch.setattr(talker_backbone, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def forward():
        hidden = owner.forward(None, positions, inputs)
        assert hidden is output
        return hidden

    model = SimpleNamespace(
        make_omni_output=lambda hidden, **kwargs: OmniOutput(text_hidden_states=hidden),
        take_batch_stop_logits=lambda: torch.zeros(1),
        merge_frame_outputs=lambda frames, stops: frames[-1],
    )
    monkeypatch.setattr(talker_multiframe, "_write_frame_embeddings", lambda *args, **kwargs: None)
    narrow = SimpleNamespace(spans=[(0, 1)], frame_zero_prepared=True, select=lambda frame: None)
    result = talker_multiframe.run(
        model=model,
        run_model=forward,
        after_forward=lambda: None,
        inputs_embeds=inputs,
        input_ids=None,
        frames=2,
        model_kwargs={},
        model_kwargs_extra={"request_token_spans": [(0, 2)], "model_intermediate_buffer": [{}]},
        narrow=narrow,
    )
    assert result.text_hidden_states.tolist() == [[1, 1, 1], [2, 2, 2]]
    assert owner.forward(None, positions.clone(), inputs) is None
    context.attn_metadata = {}
    assert owner.forward(None, positions, inputs) is None


@pytest.mark.parametrize(("max_num_seqs", "limit"), [(4, 4), (16, 16), (256, 16)])
def test_decoder_graph_cache_reuses_resident_views_and_bounds_new_entries(monkeypatch, max_num_seqs, limit):
    owner = talker_backbone.NativeTalkerGraphs(max_num_seqs)
    cache = torch.zeros(16, 1, 1, 4)
    layer = SimpleNamespace(attn_backend=talker_backbone.FlashAttentionBackend, kv_cache=cache)
    context = SimpleNamespace(no_compile_layers={"attn": layer}, attn_metadata=None)
    monkeypatch.setattr(talker_backbone, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    views = []
    for rows in range(1, limit + 1):
        item = SimpleNamespace(max_query_len=1, slot_mapping=torch.arange(rows), seq_lens=torch.ones(rows))
        embeddings = torch.zeros(rows, 4)
        context.attn_metadata = {"attn": item}
        owner.bind(embeddings)
        views.append((embeddings, context.attn_metadata, owner.current))
    for embeddings, metadata, bucket in views:
        context.attn_metadata = metadata
        owner.bind(embeddings)
        assert owner.current is bucket
    context.attn_metadata = dict(views[-1][1])
    owner.bind(views[-1][0])
    assert len(owner.buckets) == limit
    assert all(bucket is not views[0][2] for bucket in owner.buckets.values())

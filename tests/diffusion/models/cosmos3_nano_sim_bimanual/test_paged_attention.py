# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cosmos attention on the shared frame-page state and write/attention op."""

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner
from tests.diffusion.models.cosmos3_nano_sim_bimanual.test_batched_clean_commit import layers
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.pipeline_cosmos3_nano_sim_bimanual import (
    Cosmos3NanoSimBimanualPipeline,
)
from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.state_cosmos3_nano_sim_bimanual import (
    append_dense_kv_history,
)

pytestmark = pytest.mark.core_model


def runner_for_page(page, device="cpu", dtype=torch.float32):
    pipe = object.__new__(Cosmos3NanoSimBimanualPipeline)
    pipe.od_config = SimpleNamespace(model_config={})
    pipe.manifest = SimpleNamespace(
        conditioning_tokens_per_frame=4, chunk_size=2, window_frames=2, sink_frames=1, text_cache_max_len=page + 3
    )
    pipe.resolution_policy = SimpleNamespace(
        default_resolution=(1, 1), resolve=lambda *_: SimpleNamespace(tokens_per_frame=lambda _: page)
    )
    pipe.transformer = SimpleNamespace(num_hidden_layers=1, num_kv_heads_local=2, head_dim=64)
    pipe._states = OrderedDict()
    runner = make_runner(pipe, preallocate=False)
    runner.device, runner.od_config.dtype = torch.device(device), dtype
    runner.ar_diffusion_kv_config.attention_backend = "flash_attn_4"
    runner._preallocate_kv_cache(available_bytes=1 << 27)
    return runner


@pytest.mark.cpu
def test_cosmos_uses_shared_session_and_exact_frame_pages():
    runner = runner_for_page(5)
    assert runner.kv_cache.block_size == 5
    state = runner._get_or_create_session("test")

    def transformer(hidden, timestep, **kwargs):
        assert kwargs["dense_history"] is kwargs["dense_attention"] is None
        assert kwargs["paged_kv"][0].require_paged
        return SimpleNamespace(current_kv=[])

    runner.pipeline.transformer = transformer
    with runner.pipeline.bind_ar_diffusion_state("test", state):
        runner.pipeline._transformer_forward(
            SimpleNamespace(dense_kv_by_branch={}),
            torch.zeros(1, 64, 1, 1, 5),
            torch.zeros(1),
            geometry=SimpleNamespace(tokens_per_frame=lambda _: 5),
            text_kv=[],
            real_text_kv_len=3,
            frame_start=0,
            fps=15,
            action_latents=None,
            action_domain_ids=None,
            condition_vision=True,
            null_action_frame_indexes=(),
            commit_current=True,
        )
        assert state.adapter("main").completed_chunks == 1
    assert runner.pipeline._ar_diffusion_kv_state is None
    runner.close_session("test")
    assert not runner._sessions


@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("page", [394, 924])
@pytest.mark.parametrize("compiled", [False, True])
@torch.no_grad()
def test_paged_cosmos_matches_dense_across_window_rolls(page, compiled, monkeypatch):
    torch.manual_seed(42)
    runner = runner_for_page(page, "cuda", torch.bfloat16)
    state = runner._get_or_create_session("test")
    attention = layers("cuda", torch.bfloat16)[0].cross_attention
    paged_attention = torch.compile(attention, fullgraph=True) if compiled else attention
    text = [torch.randn(1, page + 3, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    history = None
    try:
        for frames, commit in [(1, True)] * 6 + [(2, False), (1, True)]:
            length = frames * page
            hidden = torch.randn(1, length, 64, device="cuda", dtype=torch.bfloat16)
            common = dict(
                text_k=text[0],
                text_v=text[1],
                real_text_kv_len=page + 3,
                freqs_cos=torch.ones(1, length, 1, 64, device="cuda", dtype=torch.bfloat16),
                freqs_sin=torch.zeros(1, length, 1, 64, device="cuda", dtype=torch.bfloat16),
                num_frames=frames,
                tokens_per_frame=page,
                action_tokens_per_frame=4,
            )
            expected, key, value = attention(hidden, dense_history=None if history is None else history[0], **common)
            context = state.get_kv_caches("main", length, commit)[0].forward_ctx
            context.max_video_tokens = (1 + 2 + frames) * page
            context.prepare(torch.device("cuda"), action_len=page + 3, query_len=length)
            inputs = context.layer_inputs(0)._replace(require_paged=True)
            actual, _, _ = paged_attention(hidden, paged_context=inputs, **common)
            torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.025)
            state.commit_paged_context("main")
            if commit:
                history = append_dense_kv_history(
                    history, [(key, value)], tokens_per_frame=page, sink_frames=1, window_frames=2
                )
        monkeypatch.setenv("VLLM_OMNI_AR_DIFFUSION_KV_GATHER", "1")
        with pytest.raises(RuntimeError, match="cannot use KV gathering"):
            paged_attention(hidden, paged_context=inputs, **common)
    finally:
        runner.close_session("test")

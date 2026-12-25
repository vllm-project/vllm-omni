# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRv2 Thinker prefix-cache restoration for Qwen2.5-Omni."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch import nn
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniConfig
from vllm.config import ModelConfig, VllmConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.distributed import parallel_state
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_omni.core.prefix_cache import stage_prefix_cache_config
from vllm_omni.model_executor.models.qwen2_5_omni import qwen2_5_omni
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration,
)
from vllm_omni.model_executor.stage_input_processors.qwen2_5_omni import (
    thinker2talker_full_payload,
)
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner, OmniAsyncOutput
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_BLOCK_SIZE = 16
_NUM_BLOCKS = 32
_THINKER_HIDDEN = 8
_TALKER_HIDDEN = 4
_AUDIO_TOKEN_ID = 50


def _kv_cache_config() -> KVCacheConfig:
    spec = AttentionSpec(block_size=_BLOCK_SIZE, num_kv_heads=1, head_size=_THINKER_HIDDEN, dtype=torch.float32)
    layer = FullAttentionManager.layer_config(spec)
    return KVCacheConfig(
        num_blocks=_NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroup.from_layers({"layer0": layer})],
    )


def _build_model(monkeypatch: pytest.MonkeyPatch, stage: str | None) -> Qwen2_5OmniForConditionalGeneration:
    hf_config = Qwen2_5OmniConfig()
    hf_config.thinker_config.text_config.vocab_size = 64
    hf_config.thinker_config.text_config.hidden_size = _THINKER_HIDDEN
    model_config = object.__new__(ModelConfig)
    model_config.hf_config = hf_config
    model_config.multimodal_config = MultiModalConfig()
    if stage is not None:
        model_config.model_stage = stage
    config = object.__new__(VllmConfig)
    config.model_config = model_config

    child = nn.Module()
    child.make_empty_intermediate_tensors = lambda: None
    child.set_suppress_start_id = lambda _start_id: None
    monkeypatch.setattr(qwen2_5_omni, "init_vllm_registered_model", lambda **kwargs: child)
    monkeypatch.setattr(Qwen2_5OmniForConditionalGeneration, "_init_special_tokens_embeddings", lambda self: None)
    return Qwen2_5OmniForConditionalGeneration(vllm_config=config)


def _bare_talker() -> Qwen2_5OmniForConditionalGeneration:
    """Minimal Talker whose hidden size differs from Thinker (like 896 vs 2048)."""

    class _Talker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
            self.config = SimpleNamespace(
                hidden_size=_TALKER_HIDDEN,
                tts_codec_mask_token_id=8296,
                tts_codec_pad_token_id=8292,
                tts_codec_start_token_id=8293,
            )

        def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
            return ids.reshape(-1, 1).to(torch.float32).expand(-1, _THINKER_HIDDEN).contiguous()

    model = object.__new__(Qwen2_5OmniForConditionalGeneration)
    nn.Module.__init__(model)
    model.model_stage = "talker"
    model.model = model.talker = _Talker()
    model.thinker_config = SimpleNamespace(
        audio_token_index=_AUDIO_TOKEN_ID, image_token_index=51, video_token_index=52
    )
    model.talker_config = model.talker.config
    model.thinker_embedding = nn.Embedding(64, _THINKER_HIDDEN)
    with torch.no_grad():
        base = torch.arange(64, dtype=torch.float32).unsqueeze(1)
        model.thinker_embedding.weight.copy_(base + torch.arange(_THINKER_HIDDEN, dtype=torch.float32) * 0.01)
    model.embed_text_bos_token = model.thinker_embedding(torch.tensor([59]))
    model.embed_text_spk_tokens = {"Chelsie": model.embed_text_bos_token}
    model.embed_text_eos_token = model.thinker_embedding(torch.tensor([60]))
    model.embed_text_pad_token = model.thinker_embedding(torch.tensor([61]))
    model.embed_codec_pad_token = torch.full((1, _THINKER_HIDDEN), 0.5)
    model.embed_codec_bos_token = torch.full((1, _THINKER_HIDDEN), 0.25)
    return model


def _step_hidden(token_ids: list[int], positions: list[int]) -> torch.Tensor:
    t = torch.tensor(token_ids, dtype=torch.float32).unsqueeze(1)
    p = torch.tensor(positions, dtype=torch.float32).unsqueeze(1)
    return (t * 100.0 + p + torch.arange(_THINKER_HIDDEN, dtype=torch.float32) * 0.1).contiguous()


class _ThinkerHarness:
    """Real MRv2 Thinker runner, prefix cache, async output, and native data plane on CPU."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.accelerator, "set_stream", lambda _stream: None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(parallel_state, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
        monkeypatch.setattr(parallel_state, "get_tp_group", lambda: SimpleNamespace(is_first_rank=True))

        thinker = _build_model(monkeypatch, "thinker")
        runner = OmniARModelRunner.__new__(OmniARModelRunner)
        runner.model = thinker
        runner.is_pooling_model = False
        runner.kv_cache_config = _kv_cache_config()
        runner.cache_config = SimpleNamespace(enable_prefix_caching=True, block_size=_BLOCK_SIZE)
        runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=2048, max_model_len=4096)
        runner.model_config = SimpleNamespace(engine_output_type="latent", max_model_len=4096)
        runner.vllm_config = SimpleNamespace(
            model_config=runner.model_config,
            kv_transfer_config=None,
            ec_transfer_config=None,
            speculative_config=None,
            max_concurrent_batches=2,
            parallel_config=SimpleNamespace(distributed_executor_backend="uni"),
        )
        runner.block_tables = SimpleNamespace(block_sizes=[_BLOCK_SIZE])
        runner.dcp_size = 1
        runner._snapshot_prefix_cache_model_policy(thinker)
        runner._init_omni_prefix_cache(is_profiling=False)
        self.runner = runner

        self.sent: list[tuple[SimpleNamespace, dict | None]] = []
        plane = OmniRunnerDataPlane(
            runner.vllm_config,
            SimpleNamespace(
                model_stage="thinker",
                async_chunk=False,
                stage_connector_config={"extra": {"role": "none"}},
                custom_process_next_stage_input_func=(
                    "vllm_omni.model_executor.stage_input_processors.qwen2_5_omni.thinker2talker_full_payload"
                ),
            ),
        )
        plane.is_data_transfer_rank = lambda: True
        plane.cleanup_finished_request = MagicMock()

        def _record_chunks(entries: list[tuple[SimpleNamespace, dict | None]], **_kw: object) -> int:
            self.sent.extend(entries)
            return len(entries)

        plane.send_chunks = _record_chunks
        self.plane = plane

    def register(self, req_id: str, prompt_ids: list[int], max_tokens: int, computed: int = 0) -> None:
        self.plane.register_request(
            SimpleNamespace(
                req_id=req_id,
                prompt_token_ids=prompt_ids,
                sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
                num_computed_tokens=computed,
            )
        )

    def step(
        self,
        rows: list[tuple[str, int, int]],
        hidden: torch.Tensor,
        sampled_tokens: list[list[int]],
        *,
        new: list[tuple[str, int, list[int]]] | None = None,
        cached: list[tuple[str, int, list[int] | None]] | None = None,
    ) -> None:
        cached = cached or []
        req_ids = [r for r, _, _ in rows]
        schedule = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id=r, num_computed_tokens=c, block_ids=[blocks]) for r, c, blocks in new or []
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[r for r, _, _ in cached],
                num_computed_tokens=[c for _, c, _ in cached],
                new_block_ids=[None if blocks is None else [blocks] for _, _, blocks in cached],
            ),
            num_scheduled_tokens={r: n for r, _, n in rows},
        )
        self.runner._prefix_cache_step_begin(schedule)
        batch = SimpleNamespace(
            req_ids=req_ids,
            num_reqs=len(rows),
            num_scheduled_tokens=np.array([n for _, _, n in rows], dtype=np.int32),
            num_computed_tokens_np=np.array([c for _, c, _ in rows], dtype=np.int32),
        )
        batch.num_tokens = batch.num_tokens_after_padding = int(hidden.shape[0])
        batch.query_start_loc_np = np.concatenate(([0], np.cumsum(batch.num_scheduled_tokens)))
        rewrite = self.runner._prefix_cache_save_mrv2(batch, hidden, {})
        finalize = self.runner._prefix_cache_output_finalizer(rewrite, None, mergeable=True)
        counts = torch.tensor([len(tokens) for tokens in sampled_tokens])
        sampler_out = SamplerOutput(
            torch.tensor(sampled_tokens, dtype=torch.long),
            None,
            None,
            counts,
            torch.zeros(len(rows), dtype=torch.long),
        )
        result = OmniAsyncOutput(
            model_runner_output=OmniModelRunnerOutput(req_ids=req_ids),
            num_sampled_tokens=counts,
            main_stream=MagicMock(),
            copy_stream=MagicMock(),
            copy_event=MagicMock(),
            sampler_output=sampler_out,
            text_hidden=hidden,
            multimodal_outputs=None,
            input_batch=batch,
            async_chunk=False,
            engine_output_type="latent",
            finalize_output=finalize,
        ).get_output()
        self.plane.reserve_outputs(req_ids)
        self.plane.complete_outputs(
            req_ids=result.req_ids,
            inter_stage_outputs=result.inter_stage_outputs,
            sampled_token_ids=result.sampled_token_ids,
            full_payload_token_ranges=result.full_payload_token_ranges,
            full_payload_prefix_cache_keys=result.full_payload_prefix_cache_keys,
        )

    def finish(self, *req_ids: str) -> dict[str, dict | None]:
        self.plane.request_terminal(set(req_ids))
        self.runner._prefix_cache_step_begin(SimpleNamespace(finished_req_ids=set(req_ids)))
        payloads = {snap.request_id: thinker2talker_full_payload(None, acc, snap) for snap, acc in self.sent}
        self.sent.clear()
        return payloads

    def run_request(
        self,
        req_id: str,
        prompt_ids: list[int],
        reply_ids: list[int],
        full_hidden: torch.Tensor,
        *,
        computed: int,
        prefill_blocks: list[int],
        decode_blocks: list[int],
    ) -> dict | None:
        prompt_len = len(prompt_ids)
        self.register(req_id, prompt_ids, len(reply_ids), computed)
        self.step(
            [(req_id, computed, prompt_len - computed)],
            full_hidden[computed:prompt_len],
            [[reply_ids[0]]],
            new=[(req_id, computed, prefill_blocks)],
        )
        allocated = len(prefill_blocks)
        for i in range(len(reply_ids) - 1):
            pos = prompt_len + i
            new_blocks = None
            if pos // _BLOCK_SIZE + 1 > allocated:
                new_blocks = [decode_blocks[allocated - len(prefill_blocks)]]
                allocated += 1
            self.step(
                [(req_id, pos, 1)],
                full_hidden[pos : pos + 1],
                [[reply_ids[i + 1]]],
                cached=[(req_id, pos, new_blocks)],
            )
        return self.finish(req_id)[req_id]

    def close(self) -> None:
        self.plane.close()
        self.runner._shutdown_omni_prefix_cache()


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    h = _ThinkerHarness(monkeypatch)
    try:
        yield h
    finally:
        h.close()


def _run_talker_prefill(talker: Qwen2_5OmniForConditionalGeneration, payload: dict | None, prompt_len: int):
    return talker.talker_preprocess(
        torch.zeros(prompt_len + 2, dtype=torch.long),
        None,
        **(payload or {}),
        _omni_is_prefill=True,
        _omni_prompt_len=prompt_len + 2,
        _omni_num_computed_tokens=0,
    )


@pytest.mark.parametrize("stage", ["thinker", None, "talker", "code2wav"])
def test_mrv2_prefix_cache_policy_by_stage(monkeypatch: pytest.MonkeyPatch, stage: str | None) -> None:
    model = _build_model(monkeypatch, stage)
    runner = OmniARModelRunner.__new__(OmniARModelRunner)
    runner._snapshot_prefix_cache_model_policy(model)

    is_thinker = stage in ("thinker", None)
    assert getattr(model, "supports_mrv2_prefix_cache_outputs", False) is is_thinker
    assert runner._omni_cache_policy.native_kv_cache_only is (not is_thinker)
    assert runner._omni_cache_policy.needs_full_hidden_states is is_thinker

    kv_cfg = _kv_cache_config()
    for enabled, expected in ((True, is_thinker), (False, False)):
        cfg = stage_prefix_cache_config(
            kv_cache_config=kv_cfg,
            cache_config=SimpleNamespace(enable_prefix_caching=enabled, block_size=_BLOCK_SIZE),
            kv_transfer_config=None,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=2048, max_model_len=4096),
            model_config=SimpleNamespace(max_model_len=4096),
            is_pooling_model=False,
            model_cache_policy=runner._omni_cache_policy,
        )
        assert (cfg is not None) is expected


def test_repeated_audio_prompt_prefix_hit_matches_uncached_talker_conditioning(harness: _ThinkerHarness) -> None:
    """Repeated audio prompt (76 tokens, 64 cached, 48 max_tokens) restores full hidden rows."""
    talker = _bare_talker()
    prompt_len, hit_end, max_tokens = 76, 64, 48
    prompt_ids = [1] * 12 + [_AUDIO_TOKEN_ID] * 13 + [((i % 20) + 2) for i in range(prompt_len - 25)]
    reply_ids = [((i % 20) + 30) for i in range(max_tokens)]
    full_hidden = _step_hidden(prompt_ids + reply_ids[:-1], list(range(prompt_len + max_tokens - 1)))

    payload_1 = harness.run_request(
        "req-1",
        prompt_ids,
        reply_ids,
        full_hidden,
        computed=0,
        prefill_blocks=[0, 1, 2, 3, 4],
        decode_blocks=[10, 11, 12],
    )
    assert payload_1 is not None
    ids_1, embeds_1, updates_1 = _run_talker_prefill(talker, payload_1, prompt_len)

    payload_2 = harness.run_request(
        "req-2",
        prompt_ids,
        reply_ids,
        full_hidden,
        computed=hit_end,
        prefill_blocks=[0, 1, 2, 3, 5],
        decode_blocks=[13, 14, 15],
    )
    ids_2, embeds_2, updates_2 = _run_talker_prefill(talker, payload_2, prompt_len)
    assert payload_2 is not None
    assert payload_2["ids"] == payload_1["ids"]
    torch.testing.assert_close(payload_2["embed"]["prefill"], payload_1["embed"]["prefill"])
    torch.testing.assert_close(payload_2["hidden_states"]["output"], payload_1["hidden_states"]["output"])
    assert torch.equal(ids_2, ids_1)
    torch.testing.assert_close(embeds_2, embeds_1)
    torch.testing.assert_close(updates_2["embed"]["thinker_reply"], updates_1["embed"]["thinker_reply"])


def test_partial_prefix_hit_and_different_prompt_miss_in_mixed_batch(harness: _ThinkerHarness) -> None:
    """Partial audio prefix hit in a mixed batch rewrites only the hitting row without cross-contamination."""
    talker = _bare_talker()
    seed_prompt = [1] * 12 + [_AUDIO_TOKEN_ID] * 13 + [5] * 23
    seed_reply = [31, 32, 33]
    seed_hidden = _step_hidden(seed_prompt + seed_reply[:-1], list(range(len(seed_prompt) + len(seed_reply) - 1)))
    harness.run_request(
        "seed", seed_prompt, seed_reply, seed_hidden, computed=0, prefill_blocks=[0, 1, 2], decode_blocks=[3]
    )

    miss_prompt = [9] * 20
    miss_hidden = _step_hidden(miss_prompt, list(range(len(miss_prompt))))
    hit_prompt = seed_prompt[:32] + [11] * 24
    hit_expected = torch.cat([seed_hidden[:32], _step_hidden(hit_prompt[32:], list(range(32, 56)))], dim=0)
    harness.register("miss", miss_prompt, max_tokens=2, computed=0)
    harness.register("partial-hit", hit_prompt, max_tokens=2, computed=32)
    harness.step(
        [("miss", 0, len(miss_prompt)), ("partial-hit", 32, len(hit_prompt) - 32)],
        torch.cat([miss_hidden, hit_expected[32:]], dim=0),
        [[40], [41]],
        new=[("miss", 0, [4, 5]), ("partial-hit", 32, [0, 1, 6, 7])],
    )
    harness.step(
        [("miss", len(miss_prompt), 1), ("partial-hit", len(hit_prompt), 1)],
        torch.cat([_step_hidden([40], [len(miss_prompt)]), _step_hidden([41], [len(hit_prompt)])], dim=0),
        [[42], [43]],
        cached=[("miss", len(miss_prompt), None), ("partial-hit", len(hit_prompt), None)],
    )
    by_req = harness.finish("miss", "partial-hit")
    miss_payload, hit_payload = by_req["miss"], by_req["partial-hit"]
    assert miss_payload is not None and hit_payload is not None
    torch.testing.assert_close(miss_payload["embed"]["prefill"], miss_hidden)
    torch.testing.assert_close(hit_payload["embed"]["prefill"], hit_expected)
    _run_talker_prefill(talker, miss_payload, len(miss_prompt))
    _run_talker_prefill(talker, hit_payload, len(hit_prompt))


def test_short_text_repeat_prefix_hit_avoids_silent_prefill_corruption(harness: _ThinkerHarness) -> None:
    """Short text repeat (uncached + decode >= prompt_len) must not shift decode rows into embed.prefill."""
    prompt = [7] * 24
    reply = [((i % 15) + 20) for i in range(21)]
    full_hidden = _step_hidden(prompt + reply[:-1], list(range(len(prompt) + len(reply) - 1)))

    p1 = harness.run_request(
        "text-1", prompt, reply, full_hidden, computed=0, prefill_blocks=[8, 9], decode_blocks=[10]
    )
    p2 = harness.run_request(
        "text-2", prompt, reply, full_hidden, computed=16, prefill_blocks=[8, 11], decode_blocks=[12]
    )
    assert p1 is not None and p2 is not None
    torch.testing.assert_close(p2["embed"]["prefill"], full_hidden[: len(prompt)])
    torch.testing.assert_close(p2["embed"]["prefill"], p1["embed"]["prefill"])
    torch.testing.assert_close(p2["hidden_states"]["output"], p1["hidden_states"]["output"])


def test_chunked_prefill_on_prefix_hit_preserves_full_prompt_payload(harness: _ThinkerHarness) -> None:
    """Chunked prefill after a prefix hit merges cached blocks once and appends subsequent chunks."""
    prompt_len = 76
    prompt_ids = [1] * 12 + [_AUDIO_TOKEN_ID] * 13 + [4] * (prompt_len - 25)
    reply_ids = [35, 36, 37]
    full_hidden = _step_hidden(prompt_ids + reply_ids[:-1], list(range(prompt_len + len(reply_ids) - 1)))

    harness.run_request(
        "seed", prompt_ids, reply_ids, full_hidden, computed=0, prefill_blocks=[0, 1, 2, 3, 4], decode_blocks=[10]
    )
    harness.register("chunked-hit", prompt_ids, max_tokens=len(reply_ids), computed=48)
    harness.step([("chunked-hit", 48, 16)], full_hidden[48:64], [[]], new=[("chunked-hit", 48, [0, 1, 2, 5])])
    harness.step([("chunked-hit", 64, 12)], full_hidden[64:76], [[reply_ids[0]]], cached=[("chunked-hit", 64, [6])])
    for i in range(len(reply_ids) - 1):
        pos = prompt_len + i
        harness.step(
            [("chunked-hit", pos, 1)],
            full_hidden[pos : pos + 1],
            [[reply_ids[i + 1]]],
            cached=[("chunked-hit", pos, None)],
        )
    payload = harness.finish("chunked-hit")["chunked-hit"]
    assert payload is not None
    torch.testing.assert_close(payload["embed"]["prefill"], full_hidden[:prompt_len])
    torch.testing.assert_close(payload["hidden_states"]["output"], full_hidden[prompt_len:])

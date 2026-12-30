# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 first-append cache admission with real attention and recurrent block managers."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pybase64
import pytest
import torch
from vllm.config import CacheConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec, ManagerConfig
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import OPTIONS_KEY
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tools import CONTEXT
from vllm_omni.model_executor.models.minicpmo_5_5.pipeline import MINICPMO55_ARCH, MINICPMO_5_5_THINKER_ONLY_PIPELINE
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

BLOCK = 16
STATIC = 4 * BLOCK
PROMPT = STATIC + BLOCK


def _scheduler(
    *,
    async_mode=False,
    enabled=True,
    checkpoints=False,
    gdn_groups=1,
    kv_group=0,
    model_arch=MINICPMO55_ARCH,
    prefix_policy=MINICPMO_5_5_THINKER_ONLY_PIPELINE.stages[0].scheduler_prefix_policy,
):
    block = BLOCK
    init_none_hash(sha256)
    cfg = VllmConfig()
    cfg.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=True,
        is_encoder_decoder=False,
        max_model_len=1024,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        recompute_preemption="fail",
        model_arch=model_arch,
        scheduler_prefix_policy=prefix_policy,
        model_stage="llm",
        session_mode="duplex",
        use_v2_model_runner=True,
        async_chunk=False,
        supports_native_mrv2_data_plane=True,
        stage_id=0,
    )
    cfg.scheduler_config = SchedulerConfig(
        max_model_len=1024,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        is_encoder_decoder=False,
        async_scheduling=async_mode,
    )
    cfg.cache_config = CacheConfig(block_size=block, enable_prefix_caching=enabled)
    cfg.cache_config.num_gpu_blocks = 64
    attn = AttentionSpec(block_size=block, num_kv_heads=1, head_size=16, dtype=torch.float16)
    recurrent = MambaSpec(block_size=block, shapes=((block, 32),), dtypes=(torch.float16,))
    groups = [
        KVCacheGroup(
            {f"gdn_{i}": recurrent},
            ManagerConfig(
                MambaManager,
                MambaManager.Params(
                    enable_prefix_caching=enabled,
                    num_prefill_checkpoint_blocks=int(checkpoints),
                    prefill_checkpoint_alignment=block if checkpoints else None,
                ),
            ),
            block,
        )
        for i in range(gdn_groups)
    ]
    groups.insert(
        kv_group,
        KVCacheGroup({"attn": attn}, ManagerConfig(FullAttentionManager, FullAttentionManager.Params()), block),
    )
    kv = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
        hash_block_size=block,
        cache_hit_alignment_tokens=block,
    )
    cls = OmniARAsyncScheduler if async_mode else OmniARScheduler
    return cls(cfg, kv, Mock(spec=StructuredOutputManager), block)


def _request(name, *, salt="tenant", ref=0, tool=3, epoch=0):
    before = [1] * 4
    reference_tokens = 10 if ref is not None else 0
    after = [2] * (2 * BLOCK - len(before) - reference_tokens) + [tool] + [2] * (2 * BLOCK - 1)
    runtime = {
        OPTIONS_KEY: {"slot_protocol": True},
        CONTEXT: [before, after],
        "duplex_first_append_context_tokens": STATIC,
    }
    if ref is not None:
        pcm = torch.full((16000,), float(ref), dtype=torch.float32).numpy().tobytes()
        runtime.update(
            ref_audio_format="pcm_f32le",
            ref_audio_sample_rate_hz=16000,
            ref_audio_data=pybase64.b64encode(pcm).decode("ascii"),
        )
    duplex = {
        "session_id": f"session-{name}",
        "epoch": epoch,
        "seq": 1,
        "data_plane": True,
        "scheduler_token_budget": PROMPT,
        "runtime_config": runtime,
        "payload": {},
    }
    return OmniRequest(
        request_id=name,
        prompt_token_ids=[0] * PROMPT,
        sampling_params=SamplingParams(max_tokens=4, temperature=0),
        pooling_params=None,
        resumable=True,
        model_intermediate_buffer={"duplex": duplex},
        block_hasher=get_request_block_hasher(BLOCK, sha256),
        cache_salt=salt,
    )


def _prefill_output(req_id, errors=None):
    output = OmniModelRunnerOutput(
        req_ids=[req_id], sampled_token_ids=[[]], logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
    )
    output.multimodal_outputs = output.inter_stage_outputs = [{}]
    output.request_errors = errors
    return output


def _prime_every_block(scheduler, **kwargs):
    source = _request("source", **kwargs)
    scheduler.max_num_scheduled_tokens = BLOCK
    scheduler.add_request(source)
    for _ in range(PROMPT // BLOCK):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"source": BLOCK}
        scheduler.update_from_output(step, _prefill_output(source.request_id))
    scheduler.finish_requests(["source"], RequestStatus.FINISHED_ABORTED)
    scheduler.max_num_scheduled_tokens = 512
    pool = scheduler.kv_cache_manager.block_pool
    groups = list(range(len(scheduler.kv_cache_manager.coordinator.single_type_managers)))
    return [pool.get_cached_block(key, groups) for key in source.block_hashes[: STATIC // BLOCK]]


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("kv_group", "evicted", "expected"),
    [
        (0, (), 64),
        (3, ((3, 1),), 48),
        (1, ((3, 0), (2, 2), (1, 3)), 16),
        (2, ((2, 2), (1, 3)), 16),
        (0, ((3, 3), (2, 3), (1, 3), (0, 3)), 0),
    ],
)
def test_joint_gdn_boundary(async_mode, kv_group, evicted, expected):
    scheduler = _scheduler(async_mode=async_mode, gdn_groups=3, kv_group=kv_group)
    cached = _prime_every_block(scheduler)
    scheduler.kv_cache_manager.block_pool.evict_blocks({cached[row][gid].block_id for row, gid in evicted})
    scheduler.add_request(_request("target"))
    (item,) = scheduler.schedule().scheduled_new_reqs
    assert item.num_computed_tokens == expected
    hit = item.local_duplex_hit
    if not expected:
        assert hit is None
        return
    assert hit.matches(item) and hit.kv_group == kv_group
    row = cached[expected // BLOCK - 1]
    assert hit.recurrent_blocks == tuple(block.block_id for gid, block in enumerate(row) if gid != kv_group)


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("bad_group", [0, 2, 3])
def test_worker_rejects_one_stale_gdn_group(thinker, async_mode, bad_group):
    scheduler = _scheduler(async_mode=async_mode, gdn_groups=3, kv_group=1)
    _prime_every_block(scheduler)
    for name in ("stale", "peer"):
        scheduler.add_request(_request(name))
    stale, peer = scheduler.schedule().scheduled_new_reqs
    assert stale.num_computed_tokens == peer.num_computed_tokens == STATIC
    stale.block_ids[bad_group][STATIC // BLOCK - 1] = stale.block_ids[1][0]
    assert not stale.local_duplex_hit.matches(stale)
    thinker.accept_local_duplex_prefix(stale)
    thinker.accept_local_duplex_prefix(peer)
    (failed, errors), (bad, good) = _run_prefill(thinker, stale, peer)
    assert failed.tolist() == [True, False] and set(errors) == {stale.req_id}
    assert "canvas_positions" not in bad
    assert torch.equal(good["canvas_positions"], torch.arange(STATIC, PROMPT).expand(3, -1))


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    ("evicted", "expected"),
    [
        ((), 64),
        (("last_state",), 48),
        (("second_state",), 64),
        (("kv_gap",), 32),
        (("first_kv",), 0),
        (("all_states",), 0),
        (("kv_gap", "second_state"), 16),
    ],
)
def test_only_jointly_cached_rows_are_admitted(async_mode, evicted, expected):
    scheduler = _scheduler(async_mode=async_mode)
    pool = scheduler.kv_cache_manager.block_pool
    cached = _prime_every_block(scheduler)
    targets = {
        "last_state": [cached[-1][1]],
        "kv_gap": [cached[2][0]],
        "first_kv": [cached[0][0]],
        "all_states": [pair[1] for pair in cached],
        "second_state": [cached[1][1]],
    }
    pool.evict_blocks({block.block_id for name in evicted for block in targets[name]})
    scheduler.add_request(_request("target"))
    step = scheduler.schedule()
    (data,) = step.scheduled_new_reqs
    assert data.num_computed_tokens == expected
    assert list(data.prefill_token_ids) == [0] * PROMPT
    hit = data.local_duplex_hit
    if expected:
        assert hit.matches(data)
        assert hit.num_tokens == expected
        assert hit.recurrent_blocks == (cached[expected // BLOCK - 1][1].block_id,)
    else:
        assert hit is None


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_prefix_policy_follows_stage_across_architecture_aliases(async_mode):
    scheduler = _scheduler(async_mode=async_mode, model_arch="AlternateThinker")
    _prime_every_block(scheduler)
    for req in (_request("changed", tool=4), _request("other", ref=1), _request("same")):
        scheduler.add_request(req)
    batch = {item.req_id: item for item in scheduler.schedule().scheduled_new_reqs}
    assert {key: item.num_computed_tokens for key, item in batch.items()} == {
        "changed": 2 * BLOCK,
        "other": 0,
        "same": STATIC,
    }
    assert batch["changed"].local_duplex_hit.matches(batch["changed"])
    assert batch["same"].local_duplex_hit.matches(batch["same"])
    assert batch["other"].local_duplex_hit is None


@pytest.mark.parametrize("model_arch", ["UnrelatedModel", MINICPMO55_ARCH])
def test_stage_without_policy_keeps_ordinary_token_lookup(model_arch):
    scheduler = _scheduler(model_arch=model_arch, prefix_policy=None)
    _prime_every_block(scheduler)
    req = _request("ordinary")
    req.model_intermediate_buffer = None
    scheduler.add_request(req)
    (item,) = scheduler.schedule().scheduled_new_reqs
    assert item.num_computed_tokens == STATIC
    assert item.local_duplex_hit is None


@pytest.mark.parametrize("case", ["apc_off", "no_context", "invalid_audio", "no_read", "later_append", "window"])
def test_unsupported_inputs_take_the_cold_path(case):
    scheduler = _scheduler(enabled=case != "apc_off")
    _prime_every_block(scheduler)
    req = _request("fresh")
    env = req.model_intermediate_buffer["duplex"]
    if case == "no_context":
        del env["runtime_config"][CONTEXT]
    elif case == "invalid_audio":
        env["runtime_config"]["ref_audio_data"] = "AQ=="
    elif case == "no_read":
        req.prefix_cache_hit_limit = 0
    elif case == "later_append":
        env["seq"] = 2
    elif case == "window":
        env["stage0_window"] = {"replay_cut": True}
    scheduler.add_request(req)
    (data,) = scheduler.schedule().scheduled_new_reqs
    assert data.num_computed_tokens == 0
    assert data.local_duplex_hit is None


def test_retry_after_block_recycling_discards_the_first_hit():
    scheduler = _scheduler()
    pool = scheduler.kv_cache_manager.block_pool
    cached = _prime_every_block(scheduler)
    request = _request("retry")
    scheduler.add_request(request)
    assert scheduler._get_local_prefix_cache_hit(request)[1] == STATIC
    recycled = pool.get_new_blocks(pool.get_num_free_blocks())
    assert {block.block_id for pair in cached for block in pair} <= {b.block_id for b in recycled}
    pool.free_blocks(recycled)
    (data,) = scheduler.schedule().scheduled_new_reqs
    assert data.num_computed_tokens == 0
    assert data.local_duplex_hit is None


@pytest.mark.parametrize("gdn_groups", [1, 3])
def test_abort_does_not_release_another_sessions_blocks(gdn_groups):
    scheduler = _scheduler(gdn_groups=gdn_groups)
    pool = scheduler.kv_cache_manager.block_pool
    _prime_every_block(scheduler)
    scheduler.add_request(_request("a"))
    scheduler.add_request(_request("b"))
    first, second = scheduler.schedule().scheduled_new_reqs
    hit = second.local_duplex_hit
    assert hit.matches(second)
    assert not hit.matches(first)
    scheduler.finish_requests([first.req_id], RequestStatus.FINISHED_ABORTED)
    pinned = {*hit.kv_blocks, *hit.recurrent_blocks}
    recycled = pool.get_new_blocks(pool.get_num_free_blocks())
    assert pinned.isdisjoint(b.block_id for b in recycled)
    pool.free_blocks(recycled)
    scheduler.finish_requests([second.req_id], RequestStatus.FINISHED_ABORTED)
    assert all(pool.blocks[i].ref_cnt == 0 for i in pinned)


@pytest.mark.parametrize("gdn_groups", [1, 3])
@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_interleaved_sessions_respect_content_and_cache_salt(gdn_groups, async_mode):
    scheduler = _scheduler(gdn_groups=gdn_groups, async_mode=async_mode)
    _prime_every_block(scheduler)
    scheduler.add_request(_request("new-tenant", salt="other"))
    scheduler.add_request(_request("new-clip", ref=1))
    scheduler.add_request(_request("new-tool", tool=4))
    scheduler.add_request(_request("same"))
    data = scheduler.schedule().scheduled_new_reqs
    assert {req.req_id: req.num_computed_tokens for req in data} == {
        "new-tenant": 0,
        "new-clip": 0,
        "new-tool": 32,
        "same": 64,
    }
    for item in data:
        if item.num_computed_tokens:
            assert item.local_duplex_hit.matches(item)
            assert item.local_duplex_hit.session_id == "session-" + item.req_id
        else:
            assert item.local_duplex_hit is None


@pytest.fixture
def thinker(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration

    model = MiniCPMO55OmniForConditionalGeneration.__new__(MiniCPMO55OmniForConditionalGeneration)
    helper = SimpleNamespace(sessions={}, image_start_token_id=100, image_end_token_id=101)

    def session_state(helper, sid, duplex):
        state = SimpleNamespace(
            session_id=sid,
            prepared_append_identity=(duplex["epoch"], 1),
            context_token_ids=[1] * STATIC,
            prepared_input_token_ids=[1] * PROMPT,
        )
        helper.sessions[sid] = state
        return state

    def prepare(self, ids, embeds, **kwargs):
        duplex = kwargs["duplex"]
        if duplex["session_id"] not in helper.sessions:
            session_state(helper, duplex["session_id"], duplex)
        return ids, embeds, {"duplex": {"success": True}}

    monkeypatch.setattr(model, "_duplex_data_plane_helper", lambda: helper)
    monkeypatch.setattr(model, "_minicpmo45_duplex_session_state", session_state)
    monkeypatch.setattr(MiniCPMO45OmniForConditionalGeneration, "preprocess", prepare)
    return model


def _run_prefill(thinker, *items):
    from vllm_omni.worker.model_states.intermediate_buffer import OmniIntermediateBuffer
    from vllm_omni.worker.model_states.omni_model_state import OmniModelState

    size = len(items)
    runner = OmniModelState.__new__(OmniModelState)
    runner.has_preprocess = runner.preprocess_keeps_mm_inputs = True
    runner.model = thinker
    runner.intermediate_buffer = OmniIntermediateBuffer(size)
    for index, item in enumerate(items):
        runner.intermediate_buffer.add_request(index, item)
    batch = SimpleNamespace(
        num_reqs=size,
        num_tokens=size * BLOCK,
        req_ids=[item.req_id for item in items],
        idx_mapping_np=np.arange(size),
        query_start_loc_np=np.arange(size + 1) * BLOCK,
        num_scheduled_tokens=np.full(size, BLOCK),
    )
    reqs = SimpleNamespace(
        prompt_len=np.full(size, PROMPT),
        num_computed_tokens_np=np.array([item.num_computed_tokens for item in items]),
    )
    inputs = {"input_ids": torch.zeros(size * BLOCK, dtype=torch.long), "inputs_embeds": torch.zeros(size * BLOCK, 8)}
    runner.run_preprocess(batch, inputs, reqs)
    return runner.get_request_errors(), runner.intermediate_buffer.gather(batch)


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("primed", [False, True], ids=["cold", "partial"])
def test_rejected_prefill_does_not_extend_retry_prefix(thinker, async_mode, primed):
    scheduler = _scheduler(async_mode=async_mode)
    if primed:
        _prime_every_block(scheduler, tool=4)
    scheduler.max_num_scheduled_tokens = BLOCK
    req = _request("rejected", tool=3)
    scheduler.add_request(req)
    step = scheduler.schedule()
    (item,) = step.scheduled_new_reqs
    verified = 2 * BLOCK if primed else 0
    assert item.num_computed_tokens == verified
    assert step.num_scheduled_tokens == {item.req_id: BLOCK}

    if primed:
        item.local_duplex_hit = replace(item.local_duplex_hit, request_id="old")
    else:
        duplex = item.model_intermediate_buffer["duplex"]
        state = thinker._minicpmo45_duplex_session_state(
            thinker._duplex_data_plane_helper(), duplex["session_id"], duplex
        )
        state.prepared_input_token_ids.pop()
    thinker.accept_local_duplex_prefix(item)
    (failed, errors), (row,) = _run_prefill(thinker, item)
    assert failed.tolist() == [True] and "scheduled at" in errors[item.req_id]
    assert "canvas_positions" not in row
    scheduler.update_from_output(step, _prefill_output(item.req_id, errors))
    assert req.status == RequestStatus.FINISHED_ERROR
    pool = scheduler.kv_cache_manager.block_pool
    failed_key = req.block_hashes[verified // BLOCK]
    cached = [pool.get_cached_block(failed_key, [group]) for group in (0, 1)]

    scheduler.add_request(_request("retry", tool=3))
    (retry,) = scheduler.schedule().scheduled_new_reqs
    assert retry.num_computed_tokens == verified
    assert cached == [None, None]
    if primed:
        assert retry.local_duplex_hit.matches(retry)
    else:
        assert retry.local_duplex_hit is None


@pytest.mark.parametrize("abort", [False, True], ids=["reject", "abort"])
def test_async_prefill_only_reuses_confirmed_chunks(abort):
    scheduler = _scheduler(async_mode=True)
    scheduler.max_num_scheduled_tokens = BLOCK
    writer = _request("writer")
    scheduler.add_request(writer)
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert writer.num_in_flight_tokens == 2 * BLOCK

    reader = _request("reader")
    scheduler.add_request(reader)
    assert scheduler._get_local_prefix_cache_hit(reader)[1] == 0
    scheduler.update_from_output(first, _prefill_output("writer"))
    assert scheduler._get_local_prefix_cache_hit(reader)[1] == BLOCK

    third = scheduler.schedule()
    assert third.num_scheduled_tokens == {"writer": BLOCK}
    if abort:
        scheduler.finish_requests(["writer"], RequestStatus.FINISHED_ABORTED)
        scheduler.update_from_output(second, _prefill_output("writer"))
    else:
        scheduler.update_from_output(second, _prefill_output("writer", {"writer": "rejected"}))
        assert writer.status == RequestStatus.FINISHED_ERROR
    assert scheduler._get_local_prefix_cache_hit(reader)[1] == BLOCK
    scheduler.update_from_output(third, _prefill_output("writer"))
    (retry,) = scheduler.schedule().scheduled_new_reqs
    assert retry.num_computed_tokens == BLOCK
    assert retry.local_duplex_hit.matches(retry)


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
def test_same_batch_reader_cannot_use_a_refilled_attention_gap(async_mode):
    scheduler = _scheduler(async_mode=async_mode)
    cached = _prime_every_block(scheduler)
    scheduler.kv_cache_manager.block_pool.evict_blocks({cached[2][0].block_id})
    for name in ("writer", "reader"):
        scheduler.add_request(_request(name))

    writer, reader = scheduler.schedule().scheduled_new_reqs
    for item in (writer, reader):
        assert item.num_computed_tokens == 2 * BLOCK
        assert item.local_duplex_hit.matches(item)
    assert writer.block_ids[0][2] != reader.block_ids[0][2]


def test_rejected_prefill_preserves_a_recycled_detached_checkpoint():
    scheduler = _scheduler(async_mode=True, checkpoints=True)
    scheduler.max_num_scheduled_tokens = 2 * BLOCK
    scheduler.add_request(_request("writer"))
    step = scheduler.schedule()
    pool = scheduler.kv_cache_manager.block_pool
    block = pool.blocks[step.mamba_prefill_checkpoints[1]["writer"][1]]
    assert block.ref_cnt == 0 and block.block_hash is not None

    other = _request("other", salt="other")
    scheduler.add_request(other)
    recycled = pool.get_new_blocks(pool.get_num_free_blocks())
    assert block in recycled
    pool.cache_full_blocks(other, [block], 0, 1, BLOCK, 1, materialized=True)
    assert pool.get_cached_block(other.block_hashes[0], [1]) == [block]
    scheduler.update_from_output(step, _prefill_output("writer", {"writer": "rejected"}))
    assert pool.get_cached_block(other.block_hashes[0], [1]) == [block]
    pool.free_blocks(recycled)


@pytest.mark.parametrize("async_mode", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("reject", [False, True])
def test_all_gdn_checkpoints_require_confirmed_prefill(async_mode, reject):
    scheduler = _scheduler(async_mode=async_mode, checkpoints=True, gdn_groups=3)
    scheduler.add_request(_request("writer"))
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"writer": PROMPT}
    checkpoints = step.mamba_prefill_checkpoints
    assert set(checkpoints) == {1, 2, 3}
    assert all(group["writer"][0] == STATIC for group in checkpoints.values())
    reader = _request("reader")
    scheduler.add_request(reader)
    assert scheduler._get_local_prefix_cache_hit(reader)[1] == 0
    scheduler.update_from_output(step, _prefill_output("writer", {"writer": "rejected"} if reject else None))
    if not reject:
        scheduler.finish_requests(["writer"], RequestStatus.FINISHED_ABORTED)
    (item,) = scheduler.schedule().scheduled_new_reqs
    assert item.num_computed_tokens == (0 if reject else STATIC)
    if reject:
        assert item.local_duplex_hit is None
    else:
        hit = item.local_duplex_hit
        assert hit.matches(item)
        assert hit.recurrent_blocks == tuple(checkpoints[i]["writer"][1] for i in (1, 2, 3))


@pytest.mark.parametrize("reject_first", [True, False])
@pytest.mark.parametrize("gdn_groups", [1, 3])
def test_async_rejection_discards_only_unconfirmed_detached_checkpoints(reject_first, gdn_groups):
    scheduler = _scheduler(async_mode=True, checkpoints=True, gdn_groups=gdn_groups)
    scheduler.max_num_scheduled_tokens = 2 * BLOCK
    req = _request("writer")
    scheduler.add_request(req)
    first = scheduler.schedule()
    second = scheduler.schedule()
    for step in (first, second):
        assert step.mamba_prefill_checkpoints[1]["writer"][0] == BLOCK

    good = _prefill_output("writer")
    bad = _prefill_output("writer", {"writer": "rejected"})
    scheduler.update_from_output(first, bad if reject_first else good)
    scheduler.update_from_output(second, good if reject_first else bad)
    pool = scheduler.kv_cache_manager.block_pool
    verified = 0 if reject_first else 2
    for index, key in enumerate(req.block_hashes[: STATIC // BLOCK]):
        for group in range(gdn_groups + 1):
            assert (pool.get_cached_block(key, [group]) is not None) == (index < verified)
    scheduler.add_request(_request("retry"))
    (retry,) = scheduler.schedule().scheduled_new_reqs
    assert retry.num_computed_tokens == verified * BLOCK


def test_async_pending_prefill_does_not_clip_another_salt():
    scheduler = _scheduler(async_mode=True)
    _prime_every_block(scheduler)
    scheduler.max_num_scheduled_tokens = BLOCK
    scheduler.add_request(_request("writer", salt="other"))
    step = scheduler.schedule()
    reader = _request("reader")
    scheduler.add_request(reader)
    assert scheduler._get_local_prefix_cache_hit(reader)[1] == STATIC
    scheduler.update_from_output(step, _prefill_output("writer", {"writer": "rejected"}))
    (retry,) = scheduler.schedule().scheduled_new_reqs
    assert retry.num_computed_tokens == STATIC


@pytest.mark.parametrize(
    "change", ["attention", "state", "other-state", "offset", "epoch", "session", "context", "replay", "request"]
)
def test_stale_hit_fails_only_its_own_prefill(thinker, change):
    scheduler = _scheduler()
    _prime_every_block(scheduler)
    scheduler.add_request(_request("one"))
    scheduler.add_request(_request("two"))
    item, peer = scheduler.schedule().scheduled_new_reqs
    hit = item.local_duplex_hit
    assert hit.matches(item)
    env = item.model_intermediate_buffer["duplex"]
    if change == "attention":
        item.block_ids[0][1] = item.block_ids[0][0]
    elif change == "state":
        item.block_ids[1][3] = 0
    elif change == "other-state":
        item.block_ids[1][3] = item.block_ids[0][0]
    elif change == "offset":
        item.num_computed_tokens -= BLOCK
    elif change == "epoch":
        env["epoch"] += 1
    elif change == "session":
        env["session_id"] = "other"
    elif change == "context":
        env["runtime_config"][CONTEXT][0][1] += 1
    elif change == "replay":
        item.replay_start = BLOCK
    else:
        item.local_duplex_hit = replace(hit, request_id="old")
    thinker.accept_local_duplex_prefix(item)
    assert not thinker._duplex_data_plane_helper().sessions
    assert not thinker._minicpmo45_duplex_request_session_map()
    thinker.accept_local_duplex_prefix(peer)

    (failed, errors), (bad, good) = _run_prefill(thinker, item, peer)
    assert failed.tolist() == [True, False]
    assert set(errors) == {item.req_id}
    assert "scheduled at" in errors[item.req_id]
    assert "canvas_positions" not in bad
    assert torch.equal(good["canvas_positions"], torch.arange(STATIC, PROMPT).expand(3, -1))


@pytest.mark.parametrize("ref", [None, 0])
def test_reordered_batch_consumes_each_prefix_once(thinker, monkeypatch, ref):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
    from vllm_omni.worker.staged_writes import StagedWrites

    scheduler = _scheduler()
    _prime_every_block(scheduler, ref=ref)
    scheduler.add_request(_request("full", ref=ref))
    scheduler.add_request(_request("short", ref=ref, tool=4))
    step = scheduler.schedule()
    batch = step.scheduled_new_reqs
    assert [item.num_computed_tokens for item in batch] == [64, 32]
    sessions = thinker._duplex_data_plane_helper().sessions

    def install(self, output):
        assert output is step
        assert not sessions

    monkeypatch.setattr(GPUModelRunner, "add_requests", install)
    runner = OmniGPUModelRunner.__new__(OmniGPUModelRunner)
    runner.model = thinker
    runner._staged_writes = StagedWrites()
    runner.add_requests(step)
    assert len(sessions) == 2
    for item in reversed(batch):
        offset = item.num_computed_tokens
        env = item.model_intermediate_buffer["duplex"]
        state = sessions[env["session_id"]]
        assert state.restored_prefix.request_id == item.req_id
        _, _, updates = thinker.preprocess(
            torch.zeros(BLOCK, dtype=torch.long),
            req_id=item.req_id,
            duplex=env,
            _omni_num_computed_tokens=offset,
            _omni_prompt_len=PROMPT,
        )
        assert state.restored_prefix is None
        assert state.canvas.start == 0
        assert torch.equal(updates["canvas_positions"], torch.arange(offset, offset + BLOCK).expand(3, -1))
        thinker.accept_local_duplex_prefix(item)
        assert state.restored_prefix is None

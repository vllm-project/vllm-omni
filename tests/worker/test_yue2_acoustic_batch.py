# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-input independent-request oracle for packed NAR batching."""

import gc
import logging
import weakref
from contextlib import contextmanager, nullcontext

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.model_executor.models.yue2 import batched_nar, yue2
from vllm_omni.model_executor.models.yue2.batched_synthesis import BatchedSynthesisQueue, decode_tiles_iter
from vllm_omni.transformers_utils.configs.yue2 import Yue2Config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def tiny_model(monkeypatch, mocker):
    torch.manual_seed(721)

    def kernels():
        return yue2._nar_pre_attention, yue2._nar_post_attention

    monkeypatch.setattr(yue2, "_nar_kernels", kernels)
    monkeypatch.setattr(batched_nar, "_nar_kernels", kernels)
    monkeypatch.setattr(yue2, "_flash_attention_fn", lambda: None)
    config = Yue2Config(
        num_hidden_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=48,
        rms_norm_eps=1e-6,
    )
    layers = nn.ModuleList([yue2._NARLayer(config) for _ in range(2)])
    fused = yue2.fuse_nar_projections(layers)
    rotary = yue2._RotaryEmbedding(8, 1000000.0)
    return mocker.Mock(
        spec=yue2.Yue2Backbone,
        config=config,
        vae2llm=nn.Linear(64, 32),
        llm2vae=nn.Linear(32, 64),
        time_embedder=yue2._TimestepEmbedder(32),
        latent_pos_embed=yue2._AudioPositionEmbedding(64, 32),
        rotary=rotary,
        model=mocker.Mock(norm=nn.RMSNorm(32, eps=1e-6)),
        vocab_size=100,
        max_position_embeddings=64,
        max_latent_frames=64,
        _timestep_shift=1.0,
        nar_weights=lambda: fused,
    )


@pytest.fixture(autouse=True)
def fixed_prefill(monkeypatch):
    original = yue2.CachedNAR._prefill

    def prefill(self):
        if not hasattr(self.chunk, "test_condition"):
            return original(self)
        if self.keys is None:
            self.keys, self.values = (x.clone() for x in self.chunk.test_condition)
        else:
            for target, condition in zip((self.keys, self.values), self.chunk.test_condition):
                target[:, : self.ar_length].copy_(condition[:, : self.ar_length])

    monkeypatch.setattr(yue2.CachedNAR, "_prefill", prefill)


def inputs(lengths):
    chunks, conditions = [], []
    for ar, frames in lengths:
        chunks.append(yue2.Chunk(ar_tokens=list(range(ar)), noise=torch.randn(frames, 64)))
        conditions.append(tuple(torch.randn(2, ar + frames + 2, 2, 8) for _ in range(2)))
    for chunk, condition in zip(chunks, conditions):
        chunk.test_condition = condition
    return chunks, conditions


@torch.inference_mode()
@pytest.mark.parametrize(("context", "frames", "expected"), [(24, 3, [5]), (12, 6, [6, 4])])
def test_fallback_prefills_every_conditioning_token(tiny_model, mocker, context, frames, expected):
    tiny_model.vocab_size = yue2.CODEC_OFFSET + frames
    tiny_model.max_position_embeddings = context
    tiny_model.model.layers = nn.ModuleList([nn.Identity()])
    tiny_model.model.layers[0].input_layernorm = nn.Identity()
    seen = []

    def embed(ids):
        seen.append(ids.tolist())
        return torch.zeros(len(ids), 32)

    tiny_model.model.embed_tokens = embed
    tiny_model.ar_project = lambda layer, x, cos, sin: (None, x.reshape(-1, 4, 8)[:, :2], x.reshape(-1, 4, 8)[:, 2:])
    queue = BatchedSynthesisQueue(tiny_model, 1, 1, 1024)
    mocker.patch.object(queue.graph_pool, "handle", return_value=None)
    history = [yue2.CODEC_OFFSET + i for i in range(frames)]
    queue.submit(yue2._RequestState("song", mocker.Mock(seed=17), prefix_ids=[1], history=history))
    mocker.patch.object(queue, "_start_job")
    mocker.patch.object(torch.cuda, "Event")
    mocker.patch.object(queue, "stream")
    queue._admit()
    mocker.patch.object(batched_nar.BatchedCachedNAR, "velocity", side_effect=lambda state, _: state)
    list(queue._denoise([]))
    assert [len(ids) for ids in seen] == expected
    assert [token for ids in seen for token in ids[1:-1]] == history


@torch.inference_mode()
def test_paged_conditioning_reuses_ar_pages_and_matches_contiguous_solver(tiny_model, monkeypatch):
    chunk = yue2.Chunk([0, 1, 2, 3, yue2.MUSIC_END], torch.randn(4, 64))
    tiny_model.vocab_size = yue2.MUSIC_END + 1
    layers = nn.ModuleList()
    for _ in range(2):
        layer = nn.Module()
        layer.input_layernorm = nn.Identity()
        layer.post_attention_layernorm = nn.Identity()
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = nn.Identity()
        layer.mlp = nn.Identity()
        layers.append(layer)
    tiny_model.model.layers = layers
    embedding = torch.randn(5, 32)
    tiny_model.model.embed_tokens = lambda ids: embedding[torch.where(ids == yue2.MUSIC_END, 4, ids)]

    def project(layer, x, cos, sin):
        q = x.reshape(-1, 4, 8)
        return q, q[:, :2], q[:, 2:]

    tiny_model.ar_project = project
    reference = yue2.CachedNAR(tiny_model, chunk)
    expected = reference.solve(2)
    condition_k, condition_v = reference.keys, reference.values
    page_size = 4
    table = torch.tensor([[2, 0, 3]], dtype=torch.int32)
    positions = torch.arange(11)
    pages = table[0, positions // page_size].long()
    offsets = positions % page_size
    layers = [(torch.zeros(4, 4, 2, 8), torch.zeros(4, 4, 2, 8)) for _ in range(2)]
    for index, (keys, values) in enumerate(layers):
        keys[pages[:5], offsets[:5]] = condition_k[index, :5]
        values[pages[:5], offsets[:5]] = condition_v[index, :5]

    def attention(q, k, v, **kwargs):
        torch.testing.assert_close(kwargs["block_table"], table)
        assert kwargs["seqused_k"].tolist() == [11]
        assert kwargs["cu_seqlens_q"].tolist() == [0, 6] and not kwargs["causal"]
        return yue2._attention(q, k[pages, offsets], v[pages, offsets], causal=False)

    def unexpected_prefill(_):
        pytest.fail("Borrowed conditioning KV must skip prefill")

    monkeypatch.setattr(yue2.CachedNAR, "_prefill", unexpected_prefill)
    view = yue2.PagedAcousticKV.bind(layers, [2, 0, 3], 5, 4, attention, 2)
    with pytest.raises(ValueError, match="Invalid paged acoustic KV allocation"):
        yue2.PagedAcousticKV.bind(layers, [2, 0], 5, 4, attention, 2)
    with pytest.raises(ValueError, match="Invalid paged acoustic KV allocation"):
        yue2.PagedAcousticKV.bind(layers, [2, 0, 2], 5, 4, attention, 2)
    actual = yue2.CachedNAR(tiny_model, chunk, paged_kv=view).solve(2)
    torch.testing.assert_close(actual, expected)
    for index, (keys, values) in enumerate(layers):
        torch.testing.assert_close(keys[pages[:5], offsets[:5]], condition_k[index, :5])
        torch.testing.assert_close(values[pages[:5], offsets[:5]], condition_v[index, :5])


def test_paged_ready_event_can_recycle_after_wait_submission(mocker):
    event = mocker.Mock()
    pool: list[torch.cuda.Event] = []
    layers = [(torch.empty(2, 4, 1, 2), torch.empty(2, 4, 1, 2))]
    view = yue2.PagedAcousticKV.bind(layers, [0, 1], 2, 2, mocker.Mock(), 2, event)
    view.ready_event_pool = pool
    stream = mocker.patch.object(torch.cuda, "current_stream").return_value

    def wait(ready):
        assert ready is event and not pool

    stream.wait_event.side_effect = wait
    view.wait_ready()
    view.wait_ready()
    view.recycle_ready_event()
    stream.wait_event.assert_called_once_with(event)
    assert pool == [event] and view.ready_event is None


def test_audio_completion_event_is_reused_after_result_is_ready(mocker):
    pool: list[torch.cuda.Event] = []
    stream = mocker.Mock()
    event = mocker.patch.object(torch.cuda, "Event").return_value
    event.query.return_value = True
    first = yue2._SynthesisJob("first", mocker.Mock())
    second = yue2._SynthesisJob("second", mocker.Mock())
    for job in (first, second):
        job.stream = stream
        job.completion_event_pool = pool

    first._record_completion()
    assert first.done() and not pool
    first.release()
    assert first.done() and pool == [event]
    second._record_completion()
    assert second.event is event and not pool
    assert event.record.call_count == 2
    event.synchronize.assert_not_called()


@torch.inference_mode()
def test_paged_batch_keeps_variable_length_requests_separate(tiny_model, monkeypatch):
    chunks, conditions = inputs([(3, 2), (7, 5)])
    expected = torch.cat([yue2.CachedNAR(tiny_model, chunk).solve(2) for chunk in chunks])
    layers = [(torch.zeros(6, 4, 2, 8), torch.zeros(6, 4, 2, 8)) for _ in range(2)]
    views = []

    def attention(q, k, v, *, block_table, seqused_k, cu_seqlens_q, **kwargs):
        result = []
        for row, length in enumerate(seqused_k.tolist()):
            positions = torch.arange(length)
            pages = block_table[row, positions // 4].long()
            offsets = positions % 4
            query = q[cu_seqlens_q[row] : cu_seqlens_q[row + 1]]
            result.append(yue2._attention(query, k[pages, offsets], v[pages, offsets], causal=kwargs["causal"]))
        return torch.cat(result)

    for chunk, condition, page_ids in zip(chunks, conditions, ([4, 1], [5, 0, 3, 2]), strict=True):
        prefix = len(chunk.ar_tokens)
        length = prefix + len(chunk.noise) + 2
        table = torch.tensor([page_ids], dtype=torch.int32)
        positions = torch.arange(length)
        pages = table[0, positions // 4].long()
        offsets = positions % 4
        for layer, (keys, values) in enumerate(layers):
            keys[pages[:prefix], offsets[:prefix]] = condition[0][layer, :prefix]
            values[pages[:prefix], offsets[:prefix]] = condition[1][layer, :prefix]
        views.append(
            yue2.PagedAcousticKV(
                layers,
                table,
                torch.tensor([length], dtype=torch.int32),
                pages[prefix:],
                offsets[prefix:],
                prefix,
                attention,
                2,
            )
        )

    monkeypatch.setattr(yue2.CachedNAR, "_prefill", lambda _: pytest.fail("Unexpected full prefill"))
    packed = batched_nar.BatchedCachedNAR(tiny_model, chunks, paged_views=views)
    assert list(packed.prefill_iter()) == []
    torch.testing.assert_close(yue2._drain(packed.solve_iter(2)), expected)


@pytest.mark.parametrize("lengths", [[(5, 4)], [(5, 4), (5, 4)], [(3, 2), (7, 5)], [(7, 2), (3, 5), (4, 3), (6, 4)]])
@pytest.mark.parametrize("varlen", [False, True])
@torch.inference_mode()
def test_batched_solver_matches_independent_requests(tiny_model, lengths, varlen):
    chunks, _ = inputs(lengths)
    expected = [yue2.CachedNAR(tiny_model, c).solve(3) for c in chunks]
    engine = batched_nar.BatchedCachedNAR(tiny_model, chunks)

    def varlen_oracle(q, k, v, *, cu_seqlens_q, cu_seqlens_k, **kwargs):
        # Independent attention on the packed spans checks both gather indices
        # and cumulative boundaries; CUDA tests use the real flash kernel.
        outputs = []
        for qa, qb, ka, kb in zip(cu_seqlens_q[:-1], cu_seqlens_q[1:], cu_seqlens_k[:-1], cu_seqlens_k[1:]):
            outputs.append(yue2._attention(q[qa:qb], k[ka:kb], v[ka:kb], causal=False))
        return torch.cat(outputs)

    yue2._drain(engine.prefill_iter())
    if varlen:
        engine.batch_flash = varlen_oracle
    actual = yue2._drain(engine.solve_iter(3)).split(engine.lengths)
    for index, value in enumerate(expected):
        torch.testing.assert_close(actual[index], value, atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def test_request_order_and_lengths_do_not_leak_between_songs(tiny_model):
    chunks, conditions = inputs([(3, 2), (7, 5)])
    reference = batched_nar.BatchedCachedNAR(tiny_model, chunks)
    yue2._drain(reference.prefill_iter())
    first = yue2._drain(reference.solve_iter(2)).split(reference.lengths)
    # A drastically different neighbour and reversed order must not affect
    # request zero. This catches missing batch/length masks and bad offsets.
    chunks[1].noise.mul_(100)
    for value in conditions[1]:
        value.mul_(100)
    reverse = batched_nar.BatchedCachedNAR(tiny_model, chunks[::-1])
    yue2._drain(reverse.prefill_iter())
    second = yue2._drain(reverse.solve_iter(2)).split(reverse.lengths)
    torch.testing.assert_close(first[0], second[1], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("batch_size", [1, 2])
@torch.inference_mode()
def test_vae_tile_batch_matches_original_crops_and_cancellation(batch_size):
    torch.manual_seed(731)
    vae = object.__new__(yue2.YuE2VAE)
    nn.Module.__init__(vae)
    vae.config = yue2.YuE2VAEConfig(
        latent_dim=64,
        audio_channels=2,
        downsampling_ratio=16,
        decoder_config=dict(channels=8, c_mults=[1, 2], strides=[4, 4], latent_dim=64),
    )
    vae.decoder = yue2.OobleckDecoder(channels=8, latent_dim=64, c_mults=(1, 2), strides=(4, 4))
    vae.eval()
    latents = [torch.randn(n, 64) for n in (48, 48, 65, 17)]
    originals = [z.clone() for z in latents]
    expected = [vae.decode_tiled(z.T[None], core_frames=16, halo_frames=16)[0] for z in latents]
    actual = yue2._drain(decode_tiles_iter(vae, latents, batch_size, 16))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)
    actual = yue2._drain(decode_tiles_iter(vae, latents, batch_size, 16, {1}))
    assert not actual[1].count_nonzero()
    for i in (0, 2, 3):
        torch.testing.assert_close(actual[i], expected[i], atol=2e-6, rtol=2e-5)
    for latent, original in zip(latents, originals):
        assert torch.equal(latent, original)


def test_batch_member_cancellation_preserves_survivor_and_mapping(mocker):
    queue = BatchedSynthesisQueue(None, 2, 1, 1024)
    queue.members = [
        mocker.Mock(request_id=rid, first_chunk_kv=None, truncated=False) for rid in ("victim", "survivor")
    ]

    queued = mocker.Mock(request_id="queued")
    queue.waiting.append(queued)
    queue.retrying.append(queued)
    assert queue.cancel_request("queued")
    assert not queue.waiting and not queue.retrying

    fence = mocker.Mock()
    fence.query.return_value = False
    queue.active = mocker.Mock(submitted_work=0, error=None, event=fence)
    queue.active.done.return_value = False
    source = torch.tensor([[1, 1, 2, 2, 2], [1, 1, 2, 2, 2]])
    queue.active.finish.return_value = (source, False)
    queue.sizes = [2, 3]
    assert not queue.cancel_request("victim")
    assert not queue.pump() and not queue.retired
    queue.active.done.return_value = True
    fence.query.return_value = True
    queue.pump()
    assert queue.retired == {"victim"}
    assert list(queue.ready) == ["survivor"]
    audio = queue.ready["survivor"]["audio"]
    source.zero_()
    assert audio.is_contiguous() and audio._base is None
    torch.testing.assert_close(audio, torch.full((2, 3), 2))

    queue.members = [mocker.Mock(request_id=rid, first_chunk_kv=None, truncated=False) for rid in ("a", "b")]
    queue.active = job = mocker.Mock(submitted_work=0, error=None, event=fence)
    job.finish.return_value = (torch.zeros((2, 0)), True)
    fence.query.return_value = False
    assert not queue.cancel_request("a")
    assert not queue.cancel_request("b")
    assert not queue.pump()
    assert job.cancelled is True
    job.done.assert_not_called()
    job.finish.assert_not_called()
    fence.query.return_value = True
    queue.pump()
    job.finish.assert_called_once()
    assert queue.retired == {"victim", "a", "b"}
    assert queue.active is None and not queue.members
    assert list(queue.ready) == ["survivor"]


@pytest.mark.parametrize(
    "error,chain",
    [
        (None, None),
        (torch.OutOfMemoryError, None),
        (ValueError, None),
        (RuntimeError, None),
        (torch.OutOfMemoryError, "context"),
        (ValueError, "cause"),
        (ValueError, "cycle"),
        (RuntimeError, "context"),
    ],
)
def test_failed_packed_job_retries_members_once(monkeypatch, mocker, caplog, error, chain):
    from vllm_omni.model_executor.models.yue2 import batched_synthesis as module

    queue = BatchedSynthesisQueue(None, 2, 1, 1024)
    attempts, jobs, buffers = [], [], []
    monkeypatch.setattr(yue2, "logger", logging.getLogger("test.yue2.synthesis"))

    def fail():
        scratch = torch.ones(1)
        buffers.append(weakref.ref(scratch))
        raise torch.OutOfMemoryError("bad member")

    def fail_outer():
        if chain is None:
            scratch = torch.ones(1)
            buffers.append(weakref.ref(scratch))
            raise error("bad member")
        try:
            fail()
        except torch.OutOfMemoryError as inner:
            outer = error("wrapped failure")
            if chain == "cycle":
                inner.__cause__ = outer
            if chain == "context":
                raise outer
            raise outer from inner

    def job(request_id, work):
        assert all(ref() is None for ref in buffers)
        names = [s.request_id for s in queue.members]
        attempts.append(names)
        queue.sizes = [3] * len(names)
        result = yue2._SynthesisJob(request_id, work)
        result.audio = torch.full((2, sum(queue.sizes)), 0.25)
        result.finite = torch.tensor("bad" not in names)
        if "bad" in names and error:
            try:
                fail_outer()
            except (RuntimeError, ValueError) as exc:
                result.error = exc
        result.event = mocker.Mock()
        result.event.query.return_value = True
        jobs.append(result)
        mocker.patch.object(result, "start")
        mocker.patch.object(result, "done", return_value=True)
        return result

    monkeypatch.setattr(module, "_SynthesisJob", job)
    monkeypatch.setattr(BatchedSynthesisQueue, "stream", lambda self: None)
    for name in ("bad", "good"):
        queue.submit(yue2._RequestState(name, mocker.Mock(spec=yue2._RowConstants), history=[yue2.CODEC_OFFSET]))
    ready: dict[str, dict[str, torch.Tensor]] = {}
    for _ in range(5):
        outputs = queue.poll()
        assert not ready.keys() & outputs.keys()
        ready.update(outputs)
    assert set(ready) == {"bad", "good"}
    assert ready["bad"]["meta.error"].item() == 1 and ready["bad"]["audio"].numel() == 0
    if error is RuntimeError:
        assert attempts == [["bad", "good"]]
        assert ready["good"]["meta.error"].item() == 1
    else:
        assert attempts == [["bad", "good"], ["bad"], ["good"]]
        assert ready["good"]["meta.error"].item() == 0
        torch.testing.assert_close(ready["good"]["audio"], torch.full((2, 3), 0.25))
    assert not queue.active and not queue.members and not queue.waiting and not queue.retrying
    assert all(job.error is None or job.error.__traceback__ is None for job in jobs)
    assert all(ref() is None for ref in buffers)
    if chain:
        assert "OutOfMemoryError: bad member" in caplog.text
        assert f"{error.__name__}: wrapped failure" in caplog.text


def test_batch_window_deadline_full_cancel_and_drain(monkeypatch, mocker):
    from vllm_omni.model_executor.models.yue2 import batched_synthesis as module

    now = [10.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module, "_SynthesisJob", lambda *a: mocker.Mock(start=lambda stream: None, submitted_work=0))
    monkeypatch.setattr(BatchedSynthesisQueue, "stream", lambda self: None)
    queue = BatchedSynthesisQueue(None, 2, 1, 1024, batch_wait_ms=100)

    def submit(name):
        state = yue2._RequestState(name, mocker.Mock(spec=yue2._RowConstants), history=[yue2.CODEC_OFFSET])
        queue.submit(state)
        return state

    submit("a")
    queue.pump()
    assert queue.active is None
    now[0] += 0.05
    submit("b")
    queue.pump()
    assert [s.request_id for s in queue.members] == ["a", "b"]
    queue.active, queue.members = None, []
    submit("c")
    now[0] += 0.05
    submit("d")
    queue.cancel_request("c")
    now[0] += 0.06
    queue.pump()
    assert queue.active is None  # d keeps its own arrival deadline.
    now[0] += 0.05
    queue.pump()
    assert [s.request_id for s in queue.members] == ["d"]  # no AR arrivals needed.
    queue.active, queue.members = None, []
    submit("e")
    now[0] += 1
    queue.pump()
    assert [s.request_id for s in queue.members] == ["e"]  # prior job time counts.
    for cap, wait in [(1, 100), (2, 0)]:
        queue = BatchedSynthesisQueue(None, cap, 1, 1024, batch_wait_ms=wait)
        submit("immediate")
        queue.pump()
        assert queue.active is not None
    for invalid in [-1, float("nan"), float("inf"), True, "1"]:
        with pytest.raises(ValueError):
            BatchedSynthesisQueue(None, 2, 1, 1024, batch_wait_ms=invalid)


@pytest.mark.parametrize("frames", [7, 20000])
def test_token_cost_matches_real_chunk_kv_lengths(frames, mocker):
    state = yue2._RequestState(
        "cost", mocker.Mock(spec=yue2._RowConstants), prefix_ids=[1, 2, 3], history=[yue2.CODEC_OFFSET] * frames
    )
    queue = BatchedSynthesisQueue(None, 4, 1, 1024, batch_max_tokens=100)
    queue.submit(state)
    chunks = yue2.song_chunks(state.prefix_ids, [0] * frames, 17)
    assert state.acoustic_batch_tokens == max(len(c.ar_tokens) + len(c.noise) + 2 for c in chunks)


def test_token_budget_preserves_fifo_and_flushes_without_wait(monkeypatch, mocker):
    from vllm_omni.model_executor.models.yue2 import batched_synthesis as module

    monkeypatch.setattr(module.time, "monotonic", lambda: 10.0)
    monkeypatch.setattr(module, "_SynthesisJob", lambda *a: mocker.Mock(start=lambda stream: None, submitted_work=0))
    monkeypatch.setattr(BatchedSynthesisQueue, "stream", lambda self: None)
    queue = BatchedSynthesisQueue(None, 4, 1, 1024, batch_wait_ms=1000, batch_max_tokens=30)

    def submit(name, frames):
        state = yue2._RequestState(
            name, mocker.Mock(spec=yue2._RowConstants), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * frames
        )
        queue.submit(state)

    # Costs 10, 24, 10: do not skip the middle request to fill the first batch.
    submit("a", 3)
    submit("b", 10)
    submit("c", 3)
    queue.pump()
    assert [s.request_id for s in queue.members] == ["a"]
    assert [s.request_id for s in queue.waiting] == ["b", "c"]
    queue.active, queue.members = None, []
    queue.cancel_request("b")
    queue.pump()
    assert queue.active is None  # c can still wait for a compatible neighbour.
    submit("d", 8)  # Cost 20: exact budget, flush without waiting.
    queue.pump()
    assert [s.request_id for s in queue.members] == ["c", "d"]
    queue.active, queue.members = None, []
    submit("oversize", 20)
    submit("tail", 3)
    queue.pump()
    assert [s.request_id for s in queue.members] == ["oversize"]
    assert [s.request_id for s in queue.waiting] == ["tail"]


@pytest.mark.parametrize("invalid", [-1, 1.5, float("nan"), float("inf"), True, "30", None])
def test_token_budget_rejects_invalid_config(invalid):
    with pytest.raises(ValueError, match="token budget"):
        BatchedSynthesisQueue(None, 4, 1, 1024, batch_max_tokens=invalid)


@torch.inference_mode()
def test_packed_prefill_writes_final_storage_and_close_keeps_views_alive(tiny_model, monkeypatch):
    chunks, conditions = inputs([(3, 2), (7, 5), (4, 3)])
    original = yue2.CachedNAR._prefill
    members = []

    def observe(self):
        members.append(self)
        original(self)

    monkeypatch.setattr(yue2.CachedNAR, "_prefill", observe)
    engine = batched_nar.BatchedCachedNAR(tiny_model, chunks)
    assert len(list(engine.prefill_iter())) == len(chunks)
    for member, start, end, condition in zip(members, engine.key_offsets, engine.key_offsets[1:], conditions):
        for target, packed, expected in zip((member.keys, member.values), (engine.keys, engine.values), condition):
            assert target.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
            assert target.data_ptr() == packed[:, start:end].data_ptr()
            torch.testing.assert_close(target[:, : member.ar_length], expected[:, : member.ar_length], rtol=0, atol=0)
    for member in members:
        member.close()
    result = yue2._drain(engine.solve_iter(2))
    assert torch.isfinite(result).all()
    engine.close()
    assert engine.keys is None and engine.values is None


def test_supplied_condition_storage_rejects_wrong_shape(tiny_model):
    chunks, _ = inputs([(3, 2)])
    wrong = torch.zeros(2, 8, 2, 8)
    with pytest.raises(ValueError, match="Condition KV storage"):
        yue2.CachedNAR(tiny_model, chunks[0], kv=(wrong, wrong.clone()))


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_cpu_post_attention_preserves_reference(monkeypatch, available, dtype):
    monkeypatch.setattr(yue2, "_USE_FLASHINFER_SILU", available)
    torch.manual_seed(73)
    x, attn, w_o, norm, gate_up, down = [
        torch.randn(*shape, dtype=dtype) for shape in [(7, 32), (7, 4, 8), (32, 32), (32,), (96, 32), (32, 48)]
    ]
    residual = x + F.linear(attn.flatten(1), w_o)
    gate, up = F.linear(yue2._rms(residual, norm, 1e-6), gate_up).chunk(2, dim=-1)
    expected = residual + F.linear(F.silu(gate) * up, down)
    actual = yue2._nar_post_attention(x, attn, w_o, norm, gate_up, down, 1e-6)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("shape", [(7, 12288), (2, 7, 12288)])
def test_flashinfer_fake_output_contract(shape):
    x = torch.empty(shape, dtype=torch.bfloat16, device="meta")
    out = yue2._flashinfer_silu_and_mul(x)
    assert out.shape == (*shape[:-1], shape[-1] // 2)
    assert out.dtype == x.dtype and out.device == x.device
    assert out.is_contiguous()


@pytest.mark.parametrize("stream", ["side", "default"])
@pytest.mark.parametrize("failure", [None, "oom", "invalidated", "persistent", "unknown", "fatal", "wrapped_unknown"])
def test_capture_oom_reclaims_once(monkeypatch, mocker, stream, failure, caplog):
    engine = object.__new__(yue2.CachedNAR)
    engine.device = torch.device("cuda:0")
    engine.pool = (0, 1)
    engine.graph = None
    engine.state_in = torch.zeros(2, 64)
    engine.time_in = torch.zeros(())
    state = torch.ones_like(engine.state_in)
    graphs = [mocker.Mock(spec=torch.cuda.CUDAGraph) for _ in range(2)]
    factory = mocker.Mock(side_effect=graphs)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", factory)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: "default")

    @contextmanager
    def capture(graph, **kwargs):
        graph.capture_begin(**kwargs)
        try:
            yield
        finally:
            graph.capture_end()

    monkeypatch.setattr(torch.cuda, "graph", capture)
    if failure in ("invalidated", "fatal", "wrapped_unknown"):
        outer = torch.AcceleratorError("capture ended with error")
        outer.error_code = 901 if failure == "invalidated" else 700
        if failure == "wrapped_unknown":
            outer = RuntimeError("unknown capture end failure")
        graphs[0].capture_end.side_effect = outer
    refs, calls = [], []

    def velocity(*_):
        calls.append("velocity")
        if failure and (len(calls) == 1 or failure == "persistent"):
            scratch = torch.ones(8)
            refs.append(weakref.ref(scratch))
            if failure == "unknown":
                raise ValueError("unrelated failure")
            raise torch.OutOfMemoryError("capture allocation failed")
        return state.clone()

    engine._velocity = velocity
    order = []

    def synchronize(device):
        assert device == engine.device
        assert "NAR graph capture ran out of memory" in caplog.text
        assert "capture allocation failed" in caplog.text
        graphs[0].reset.assert_called_once()
        assert engine.graph is None and engine.velocity_out is None
        assert refs and all(ref() is None for ref in refs)
        order.append("synchronize")

    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: order.append("empty_cache"))
    enabled = gc.isenabled()
    gc.disable()
    try:
        if failure in ("persistent", "unknown", "fatal", "wrapped_unknown"):
            with pytest.raises((RuntimeError, ValueError)) as caught:
                engine.velocity(state, 0.5)
            if failure in ("fatal", "wrapped_unknown"):
                assert caught.value is outer
                assert isinstance(outer.__context__, torch.OutOfMemoryError)
        else:
            assert torch.equal(engine.velocity(state, 0.5), state)
            assert torch.equal(engine.velocity(state, 0.25), state)
            assert torch.equal(engine.state_in, state)
            assert engine.time_in.item() == 0.25
    finally:
        if enabled:
            gc.enable()
    retried = failure in ("oom", "invalidated", "persistent")
    assert order == (["synchronize", "empty_cache"] if retried else [])
    assert caplog.text.count("NAR graph capture ran out of memory") == int(retried)
    assert factory.call_count == len(calls) == (2 if retried else 1)
    for graph in graphs[: factory.call_count]:
        graph.capture_begin.assert_called_once_with(pool=engine.pool, capture_error_mode="thread_local")
        graph.capture_end.assert_called_once()
    if failure in (None, "oom", "invalidated"):
        graphs[int(retried)].replay.assert_has_calls([mocker.call(), mocker.call()])
    else:
        assert all(graph.replay.call_count == 0 for graph in graphs)


def test_paged_cohort_retires_only_after_nar_fence_while_vae_is_pending(mocker):
    queue = BatchedSynthesisQueue(None, 1, 1, 1024)
    state = yue2._RequestState("borrowed", mocker.Mock(), first_chunk_kv=mocker.Mock())
    queue.members = [state]

    def completed():
        yield from ()
        return [[torch.zeros(2, 64)]]

    mocker.patch.object(queue, "_denoise", return_value=completed())
    fence = mocker.patch.object(torch.cuda, "Event").return_value
    fence.query.return_value = False
    work = queue._work([])
    assert next(work) is fence
    queue.active = mocker.Mock(submitted_work=0)
    queue.active.done.return_value = False

    assert not queue.pump() and not queue.retired
    fence.query.return_value = True
    assert not queue.pump()
    assert queue.retired == {"borrowed"}
    assert queue.active is not None


def test_fixed_cohort_waits_for_all_members_then_admits_in_fcfs_order(mocker):
    queue = BatchedSynthesisQueue(None, 2, 1, 1024, batch_max_tokens=100)
    mocker.patch.object(queue, "_start_job")

    def submit(name, frames):
        queue.submit(
            yue2._RequestState(name, mocker.Mock(seed=17), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * frames)
        )

    submit("first", 13)
    submit("second", 13)
    queue._admit()
    assert [state.request_id for state in queue.members] == ["first", "second"]
    submit("head", 35)
    submit("next", 17)
    submit("short", 1)
    queue._admit()
    assert [state.request_id for state in queue.members] == ["first", "second"]
    queue.active = None
    queue._admit()
    assert [state.request_id for state in queue.members] == ["head"]
    assert [state.request_id for state in queue.waiting] == ["next", "short"]


@pytest.mark.parametrize("cancel_paged", [False, True])
@torch.inference_mode()
def test_fixed_batch_tick_handles_paged_and_contiguous_requests(tiny_model, mocker, cancel_paged):
    chunks, conditions = inputs([(3, 2), (6, 4)])
    layers = [(torch.zeros(2, 8, 2, 8), torch.zeros(2, 8, 2, 8)) for _ in range(2)]
    for depth, (keys, values) in enumerate(layers):
        keys[1, :3] = conditions[0][0][depth, :3]
        values[1, :3] = conditions[0][1][depth, :3]

    def paged_attention(q, k, v, **_):
        out = torch.zeros_like(q)
        out[:4] = yue2._attention(q[:4], k[1, :7], v[1, :7], causal=False)
        return out

    view = yue2.PagedAcousticKV.bind(layers, [1], 3, 2, paged_attention, 2)
    queue = BatchedSynthesisQueue(tiny_model, 2, 1, 1024)
    mocker.patch.object(queue.graph_pool, "handle", return_value=None)
    mocker.patch.object(queue, "stream")
    mocker.patch.object(torch.cuda, "stream", return_value=nullcontext())
    mocker.patch.object(torch.cuda, "Event")
    queue.members = [
        yue2._RequestState("paged", mocker.Mock(), first_chunk_kv=view),
        yue2._RequestState("contiguous", mocker.Mock()),
    ]
    if cancel_paged:
        queue.members.reverse()
        chunks = list(reversed(chunks))
    mocker.patch(
        "vllm_omni.model_executor.models.yue2.batched_synthesis.song_chunks",
        side_effect=[[chunk] for chunk in chunks],
    )
    velocity = mocker.spy(batched_nar.BatchedCachedNAR, "velocity")
    wait_ready = mocker.spy(yue2.PagedAcousticKV, "wait_ready")
    engines: list[yue2.CachedNAR] = []
    work = queue._denoise(engines)
    next(work)  # Contiguous prefill.
    if cancel_paged:
        assert not queue.cancel_request("paged")
    next(work)
    if cancel_paged:
        wait_ready.assert_not_called()
        assert [engine.paged_kv is not None for engine in engines] == [False]
        assert [call.args[-1] for call in velocity.call_args_list] == [20.0]
    else:
        assert [engine.paged_kv is not None for engine in engines] == [True, False]
        assert [call.args[-1] for call in velocity.call_args_list] == [20.0, 20.0]


def test_private_page_admission_chunks_to_model_context(mocker):
    queue = BatchedSynthesisQueue(mocker.Mock(max_position_embeddings=512), 1, 1, 1024)
    mocker.patch.object(queue, "_start_job")
    state = yue2._RequestState("song", mocker.Mock(seed=17), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * 300)
    queue.submit(state)
    queue._admit()
    assert not queue.waiting
    assert queue.members == [state]
    assert state.acoustic_batch_tokens == 512


@torch.inference_mode()
def test_batched_cached_nar_b1_paged_views(tiny_model, monkeypatch):
    """Test B=1 BatchedCachedNAR works with paged_views."""
    (chunk,), ((condition_k, condition_v),) = inputs([(5, 4)])

    # Create paged view
    page_size = 4
    table = torch.tensor([[2, 0, 3]], dtype=torch.int32)
    positions = torch.arange(11)
    pages = table[0, positions // page_size].long()
    offsets = positions % page_size
    layers = [(torch.zeros(4, 4, 2, 8), torch.zeros(4, 4, 2, 8)) for _ in range(2)]
    for index, (keys, values) in enumerate(layers):
        keys[pages[:5], offsets[:5]] = condition_k[index, :5]
        values[pages[:5], offsets[:5]] = condition_v[index, :5]

    def attention(q, k, v, **kwargs):
        return yue2._attention(q, k[pages, offsets], v[pages, offsets], causal=False)

    view = yue2.PagedAcousticKV.bind(layers, [2, 0, 3], 5, 4, attention, 2)

    # Prevent prefill for paged view
    monkeypatch.setattr(yue2.CachedNAR, "_prefill", lambda _: None)

    # B=1 with paged view
    engine_batched = batched_nar.BatchedCachedNAR(tiny_model, [chunk], paged_views=[view])
    yue2._drain(engine_batched.prefill_iter())
    result = yue2._drain(engine_batched.solve_iter(2))

    # Should produce valid output
    assert torch.isfinite(result).all()
    assert result.shape == (4, 64)


@pytest.fixture
@torch.inference_mode()
def cuda_model(tiny_model):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from vllm.vllm_flash_attn import flash_attn_interface

    if not flash_attn_interface.is_fa_version_supported(2):
        pytest.skip("requires FlashAttention v2")

    device = torch.device("cuda")
    dtype = torch.float16
    tiny_model.vae2llm.to(device=device, dtype=dtype)
    tiny_model.llm2vae.to(device=device, dtype=dtype)
    tiny_model.time_embedder.to(device=device, dtype=dtype)
    tiny_model.latent_pos_embed.to(device=device, dtype=dtype)
    tiny_model.model.norm.to(device=device, dtype=dtype)
    fused = tuple(
        tuple(weight.to(device=device, dtype=dtype) for weight in layer) for layer in tiny_model.nar_weights()
    )
    tiny_model.nar_weights = lambda: fused
    tiny_model.config.num_hidden_layers = 2
    tiny_model.config.num_key_value_heads = 2
    tiny_model.config.head_dim = 8
    return tiny_model


@torch.inference_mode()
def test_cuda_temporary_kv_after_cancellation(cuda_model, mocker):
    model = cuda_model
    device = model.vae2llm.weight.device
    model.max_position_embeddings = 512
    model.vocab_size = yue2.CODEC_OFFSET + 8
    model.model.embed_tokens = nn.Embedding(model.vocab_size, 32, device=device, dtype=torch.float16)
    layers = []
    for _ in range(2):
        layer = nn.Module()
        layer.input_layernorm = nn.Identity()
        layer.post_attention_layernorm = nn.Identity()
        layer.self_attn = nn.Module()
        layer.self_attn.o_proj = nn.Identity()
        layer.mlp = nn.Identity()
        layers.append(layer)
    model.model.layers = nn.ModuleList(layers)

    def project(layer, x, cos, sin):
        q = x.reshape(-1, 4, 8)
        return q, q[:, :2].contiguous(), q[:, 2:].contiguous()

    model.ar_project = project
    queue = BatchedSynthesisQueue(model, 2, 1, 1024)

    def submit(name, seed):
        queue.submit(
            yue2._RequestState(name, mocker.Mock(seed=seed), prefix_ids=[1], history=[yue2.CODEC_OFFSET + seed] * 3)
        )

    submit("A", 1)
    submit("B", 2)
    stream = queue.stream()
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(5):
            queue.pump()
            stream.synchronize()
        assert queue.active.keep[0].graph is not None
        assert not queue.cancel_request("A")
        submit("C", 3)
        queue.pump()
        assert [state.request_id for state in queue.members] == ["A", "B"]
        assert [state.request_id for state in queue.waiting] == ["C"]
        assert "A" not in queue.ready


@torch.inference_mode()
def test_cuda_paged_cohorts_capture_exact_shapes(cuda_model):
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    model = cuda_model
    device, dtype = model.vae2llm.weight.device, model.vae2llm.weight.dtype
    layers = [tuple(torch.randn(8, 16, 2, 8, device=device, dtype=dtype) for _ in range(2)) for _ in range(2)]
    for lengths, pages in [([2, 3], [1, 2]), ([7], [3])]:
        chunks = [yue2.Chunk([1, 2, 3], torch.randn(n, 64, device=device, dtype=dtype)) for n in lengths]
        views = [
            yue2.PagedAcousticKV.bind(layers, [page], 3, n, flash_attn_varlen_func, 2)
            for n, page in zip(lengths, pages, strict=True)
        ]
        engine = batched_nar.BatchedCachedNAR(model, chunks, paged_views=views)
        yue2._drain(engine.prefill_iter())
        state = torch.cat([chunk.noise for chunk in chunks])
        engine.velocity(state, 0.5)
        engine.velocity(state, 0.5)
        assert engine.graph is not None
        assert engine.state_in.shape == state.shape
        assert engine.paged_kv.write_blocks.numel() == sum(n + 2 for n in lengths)
        expected = engine._velocity(state * 0.9, torch.tensor(0.25, device=device, dtype=dtype))
        torch.testing.assert_close(engine.velocity(state * 0.9, 0.25), expected, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("path", ["batch_one", "packed"])
@pytest.mark.parametrize("finish", ["advance", "drain", "cancel"])
def test_nar_retires_before_vae_and_can_cancel_while_waiting(monkeypatch, mocker, path, finish):
    from vllm_omni.model_executor.models.yue2 import batched_synthesis as module

    ready, decoded, recorded = [False], [], []

    class Event:
        def record(self, *args):
            recorded.append(self)

        def query(self):
            return ready[0] or (all(engine.last_use is not self for engine in engines) and self is not job.waiting)

        def synchronize(self):
            ready[0] = True

    class NAR(yue2.CachedNAR):
        def __init__(self, model, chunks, pool, *, paged_views=None):
            self.lengths = [2] * (len(chunks) if isinstance(chunks, list) else 1)
            self.keys = self.values = torch.ones(1)
            self.last_use = None
            self.closed = 0
            engines.append(self)

        def prefill_iter(self):
            yield

        def solve_iter(self, steps):
            yield
            return torch.ones(sum(self.lengths), 64)

        def close(self):
            assert ready[0]
            self.keys = self.values = None
            self.closed += 1

    engines: list[NAR] = []

    def decode(vae, latents, *args):
        assert engines and all(e.closed == 1 and e.keys is None for e in engines)
        for latent in latents:
            torch.testing.assert_close(latent, torch.ones(4, 64))
        decoded.append(True)
        yield
        return [torch.ones(2, 8) for _ in latents]

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(yue2, "CachedNAR", NAR)
    monkeypatch.setattr(module, "BatchedCachedNAR", NAR)

    def chunks(*args, **kwargs):
        return [object(), object()]

    monkeypatch.setattr(yue2, "song_chunks", chunks)
    monkeypatch.setattr(module, "song_chunks", chunks)
    monkeypatch.setattr(module, "decode_tiles_iter", decode)
    model = mocker.Mock()
    model.max_position_embeddings = yue2.CONTEXT
    model._synthesis.graph_pool.handle.return_value = None
    model.vae2llm = nn.Linear(1, 1)

    queue = BatchedSynthesisQueue(model, 2, 1, 1024)
    queue.members = [
        yue2._RequestState(str(i), mocker.Mock(seed=7), prefix_ids=[1], history=[yue2.CODEC_OFFSET])
        for i in range(2 if path == "packed" else 1)
    ]
    mocker.patch.object(queue, "stream", return_value=object())
    work = queue._work
    empty = torch.empty
    mocker.patch.object(torch, "empty", side_effect=lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    job = yue2._SynthesisJob("retire", work)
    job.stream = object()
    job.work = work(job.keep)
    job.advance()
    assert job.waiting is not None and len(engines) == 2
    record_count = len(recorded)
    job.advance()
    assert len(recorded) == record_count
    assert not decoded and engines and not any(e.closed for e in engines)
    if finish == "cancel":
        job.cancel()
        assert not decoded and job.work is None and not job.keep
    else:
        if finish == "drain":
            job.drain()
        else:
            ready[0] = True
            job.advance()
        assert decoded == [True] and job.event is not None and job.error is None
        job.release()
    assert job.waiting is None
    assert all(e.closed == 1 and e.keys is None for e in engines)

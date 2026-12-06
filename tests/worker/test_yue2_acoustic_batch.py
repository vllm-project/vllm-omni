# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-input independent-request oracle for packed NAR batching."""

import gc
import weakref
from contextlib import contextmanager, nullcontext

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.model_executor.models.yue2 import batched_nar, yue2
from vllm_omni.model_executor.models.yue2.batched_synthesis import ContinuousSynthesisQueue, decode_tiles_iter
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
    queue = ContinuousSynthesisQueue(tiny_model, 1, 1, 1024)
    mocker.patch.object(queue.graph_pool, "handle", return_value=None)
    history = [yue2.CODEC_OFFSET + i for i in range(frames)]
    queue.submit(yue2._RequestState("song", mocker.Mock(seed=17), prefix_ids=[1], history=history))
    queue._admit()
    slot = queue.slots[0]
    for slot.index, chunk in enumerate(slot.chunks):
        engine, _ = queue._prepare(slot)
        assert engine.paged_kv is None and seen[-1] == chunk.ar_tokens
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
    pool = []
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
    pool = []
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


@torch.inference_mode()
def test_batched_velocity_uses_each_requests_timestep(tiny_model):
    chunks, _ = inputs([(3, 2), (7, 5)])
    times = torch.tensor([-2.0, 1.0])
    expected = torch.cat(
        [
            yue2.CachedNAR(tiny_model, chunk).velocity(chunk.noise, time)
            for chunk, time in zip(chunks, times, strict=True)
        ]
    )
    engine = batched_nar.BatchedCachedNAR(tiny_model, chunks)
    yue2._drain(engine.prefill_iter())
    actual = engine.velocity(torch.cat([chunk.noise for chunk in chunks]), times)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("lengths", [[(5, 4)], [(5, 4), (5, 4)], [(3, 2), (7, 5)], [(7, 2), (3, 5), (4, 3), (6, 4)]])
@torch.inference_mode()
def test_batched_solver_matches_independent_requests(tiny_model, lengths):
    chunks, _ = inputs(lengths)
    expected = [yue2.CachedNAR(tiny_model, c).solve(3) for c in chunks]
    engine = batched_nar.BatchedCachedNAR(tiny_model, chunks)

    yue2._drain(engine.prefill_iter())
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


@pytest.mark.parametrize("frames", [7, 20000])
def test_token_cost_matches_real_chunk_kv_lengths(frames, mocker):
    state = yue2._RequestState(
        "cost", mocker.Mock(spec=yue2._RowConstants), prefix_ids=[1, 2, 3], history=[yue2.CODEC_OFFSET] * frames
    )
    queue = ContinuousSynthesisQueue(None, 4, 1, 1024, batch_max_tokens=100)
    queue.submit(state)
    chunks = yue2.song_chunks(state.prefix_ids, [0] * frames, 17)
    assert state.acoustic_batch_tokens == max(len(c.ar_tokens) + len(c.noise) + 2 for c in chunks)


@pytest.mark.parametrize("invalid", [-1, 1.5, float("nan"), float("inf"), True, "30", None])
def test_token_budget_rejects_invalid_config(invalid):
    with pytest.raises(ValueError, match="token budget"):
        ContinuousSynthesisQueue(None, 4, 1, 1024, batch_max_tokens=invalid)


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


@pytest.mark.parametrize("finish", ["advance", "drain", "cancel"])
def test_nar_retires_before_vae_and_can_cancel_while_waiting(monkeypatch, mocker, finish):
    from vllm_omni.model_executor.models.yue2 import batched_nar
    from vllm_omni.model_executor.models.yue2 import batched_synthesis as module

    ready, engines, decoded, recorded = [False], [], [], []

    class Event:
        def record(self, *args):
            self.nar = not args
            recorded.append(self)

        def query(self):
            return ready[0] or (not self.nar and self is not job.waiting)

        def synchronize(self):
            ready[0] = True

    class NAR(yue2.CachedNAR):
        def __init__(self, model, chunks, pool, **kwargs):
            self.lengths = [2] * (len(chunks) if isinstance(chunks, list) else 1)
            self.key_offsets = list(range(0, len(self.lengths) + 1))
            self.keys = self.values = torch.ones(1, len(self.lengths), 1, 1)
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

    def decode(vae, latents, *args):
        assert engines and all(e.closed == 1 and e.keys is None for e in engines)
        for latent in latents:
            torch.testing.assert_close(latent, torch.ones(4, 64))
        decoded.append(True)
        yield
        return [torch.ones(2, 8) for _ in latents]

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(module, "BatchedCachedNAR", NAR)
    monkeypatch.setattr(batched_nar, "BatchedCachedNAR", NAR)

    def chunks(*args):
        return [object(), object()]

    monkeypatch.setattr(yue2, "song_chunks", chunks)
    monkeypatch.setattr(module, "song_chunks", chunks)
    monkeypatch.setattr(module, "decode_tiles_iter", decode)
    model = mocker.Mock()
    model._synthesis.graph_pool.handle.return_value = None
    model.vae2llm = nn.Linear(1, 1)

    def decode_one(latent):
        return (yield from decode(None, [latent]))[0]

    model._decode_latents_iter = decode_one

    def work(keep):
        return yue2.Yue2Backbone._song_iter(model, [1], [0], 7, keep)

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


def test_continuous_nar_backfills_without_resetting_running_midpoint(monkeypatch, mocker):
    from vllm_omni.model_executor.models.yue2 import batched_synthesis as synthesis

    queue = synthesis.ContinuousSynthesisQueue(None, 2, 1, 1024)
    monkeypatch.setattr(
        synthesis, "song_chunks", lambda prefix, codec, seed, context: [yue2.Chunk(prefix, torch.zeros((seed, 64)))]
    )

    def request(name, frames):
        return mocker.Mock(
            request_id=name,
            prefix_ids=[1],
            history=[yue2.CODEC_OFFSET],
            constants=mocker.Mock(seed=frames),
            first_chunk_kv=None,
        )

    queue.submit(request("existing", 3))
    queue._admit()
    existing = queue.slots[0]
    existing.evaluation = 1
    existing.value = torch.zeros((3, 64))
    existing.midpoint = torch.ones((3, 64))
    queue.submit(request("new", 5))
    queue._admit()
    newcomer = queue.slots[1]
    newcomer.value = torch.zeros((5, 64))
    for slot in queue.slots:
        slot.engine = mocker.Mock(chunk=slot.chunks[0])
    queue.submit(request("waiting", 2))
    queue._admit()
    assert [state.request_id for state in queue.waiting] == ["waiting"]

    def velocity(inputs, times):
        assert inputs[0] is existing.midpoint
        assert inputs[1] is newcomer.value
        assert times == [queue._times[1], queue._times[0]]
        return torch.ones_like(torch.cat(inputs))

    packed = mocker.Mock(lengths=[3, 5])
    packed.prefill_iter.return_value = iter(())
    packed.velocity.side_effect = velocity
    monkeypatch.setattr(synthesis, "BatchedCachedNAR", mocker.Mock(return_value=packed))
    queue._velocity_step(queue.slots)

    packed.prefill_iter.assert_called_once_with(prepared=[existing.engine, newcomer.engine])
    assert existing.evaluation == 2
    assert newcomer.evaluation == 1
    torch.testing.assert_close(existing.value, torch.full((3, 64), -1 / yue2.ODE_STEPS))
    torch.testing.assert_close(newcomer.midpoint, torch.full((5, 64), -0.5 / yue2.ODE_STEPS))
    packed.velocity.assert_called_once()


@torch.inference_mode()
def test_continuous_tick_handles_paged_and_contiguous_requests(tiny_model, mocker):
    from vllm_omni.model_executor.models.yue2.batched_synthesis import _DenoiseSlot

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
    queue = ContinuousSynthesisQueue(tiny_model, 2, 1, 1024)
    mocker.patch.object(queue.graph_pool, "handle", return_value=None)
    mocker.patch.object(queue, "stream")
    mocker.patch.object(torch.cuda, "stream", return_value=nullcontext())
    mocker.patch.object(torch.cuda, "Event")
    queue.slots[:] = [
        _DenoiseSlot(yue2._RequestState("paged", mocker.Mock(), first_chunk_kv=view), [chunks[0]]),
        _DenoiseSlot(yue2._RequestState("contiguous", mocker.Mock()), [chunks[1]]),
    ]

    assert queue.pump()
    assert set(queue.packed) == {True, False}
    for chunk, slot in zip(chunks, queue.slots, strict=True):
        assert slot.evaluation == 1
        reference = yue2.CachedNAR(tiny_model, chunk)
        velocity = reference.velocity(chunk.noise, queue._times[0])
        torch.testing.assert_close(slot.midpoint, chunk.noise - velocity * (0.5 / yue2.ODE_STEPS))


def test_continuous_cancel_waits_for_retirement_while_survivor_advances(mocker):
    from vllm_omni.model_executor.models.yue2.batched_synthesis import _DenoiseSlot

    queue = ContinuousSynthesisQueue(None, 2, 1, 1024)
    victim, survivor = [
        _DenoiseSlot(mocker.Mock(request_id=rid), [], engine=mocker.Mock()) for rid in ("victim", "survivor")
    ]
    queue.slots[:] = [victim, survivor]
    fence = mocker.Mock()
    fence.query.return_value = False
    mocker.patch.object(queue, "stream")
    mocker.patch.object(torch.cuda, "stream", return_value=nullcontext())
    mocker.patch.object(torch.cuda, "Event", side_effect=[fence, mocker.Mock(), mocker.Mock()])
    step = mocker.patch.object(queue, "_velocity_step")
    assert not queue.cancel_request("victim")
    assert not queue.cancel_request("victim")
    queue.pump()
    step.assert_called_once_with([survivor])
    victim.engine.close.assert_not_called()
    assert not queue.retired
    fence.query.return_value = True
    queue.pump()
    victim.engine.close.assert_called_once()
    assert queue.retired == {"victim"} and not queue.releasing


def test_private_page_admission_chunks_to_model_context(mocker):
    queue = ContinuousSynthesisQueue(mocker.Mock(max_position_embeddings=512), 1, 1, 1024)
    state = yue2._RequestState("song", mocker.Mock(seed=17), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * 300)
    queue.submit(state)
    queue._admit()
    assert not queue.waiting
    assert [len(chunk.noise) for chunk in queue.slots[0].chunks] == [254, 46]
    assert state.acoustic_batch_tokens == 512


def test_short_tail_chunk_frees_batch_token_budget(mocker):
    queue = ContinuousSynthesisQueue(mocker.Mock(max_position_embeddings=504), 2, 1, 1024, batch_max_tokens=504)
    for name, frames in (("long", 300), ("waiting", 198)):
        state = yue2._RequestState(
            name,
            mocker.Mock(seed=17),
            prefix_ids=[1],
            history=[yue2.CODEC_OFFSET] * frames,
            first_chunk_kv=mocker.Mock(),
        )
        queue.submit(state)
    queue._admit()
    running = queue.slots[0]
    assert [len(chunk.noise) for chunk in running.chunks] == [250, 50]
    assert queue.slots[1] is None
    running.value = running.chunks[0].noise
    running.evaluation = 2 * yue2.ODE_STEPS
    queue._collect_chunks()
    queue._admit()
    assert running.index == 1 and queue.slots[1].state.request_id == "waiting"


def test_oldest_private_request_gets_pages_before_shorter_arrivals(mocker):
    queue = ContinuousSynthesisQueue(mocker.Mock(max_position_embeddings=512), 2, 1, 1024)

    def submit(name, frames):
        queue.submit(
            yue2._RequestState(name, mocker.Mock(seed=17), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * frames)
        )

    submit("running", 1)
    queue._admit()
    submit("long", 254)
    submit("short", 1)
    queue._admit()
    assert queue.slots[1] is None
    queue._release_slot(0)
    queue._admit()
    assert queue.slots[0].state.request_id == "long"
    assert [state.request_id for state in queue.waiting] == ["short"]


def test_borrower_backfills_within_remaining_token_budget(mocker):
    queue = ContinuousSynthesisQueue(None, 2, 1, 1024, batch_max_tokens=100)

    def submit(name, frames, view=None):
        queue.submit(
            yue2._RequestState(
                name, mocker.Mock(seed=17), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * frames, first_chunk_kv=view
            )
        )

    submit("running", 28)  # 60 tokens
    queue._admit()
    submit("private", 23)  # 50 tokens
    submit("smaller-private", 8)
    submit("borrower", 8, mocker.Mock())  # 20 tokens
    queue._admit()
    assert [slot.state.request_id for slot in queue.slots] == ["running", "borrower"]
    assert [state.request_id for state in queue.waiting] == ["private", "smaller-private"]


def test_token_reservation_bounds_repeated_borrower_backfill(mocker):
    queue = ContinuousSynthesisQueue(None, 2, 1, 1024, batch_max_tokens=100)

    def submit(name, frames, borrowed=True):
        state = yue2._RequestState(name, mocker.Mock(seed=17), prefix_ids=[1], history=[yue2.CODEC_OFFSET] * frames)
        if borrowed:
            state.first_chunk_kv = mocker.Mock()
        queue.submit(state)

    submit("A", 13)
    submit("B", 13)
    queue._admit()
    submit("long", 38, borrowed=False)
    submit("C", 13)
    queue._release_slot(0)
    queue._admit()
    assert queue.slots[0].state.request_id == "C"
    queue._release_slot(1)
    submit("D", 13)
    queue._admit()
    assert queue.slots[1] is None
    queue._release_slot(0)
    queue._admit()
    assert queue.slots[0].state.request_id == "long"


def test_graph_pool_roundup_query_length():
    """Test _NARGraphPool roundup_query_length method."""
    pool = yue2._NARGraphPool()

    # Test various query lengths
    assert pool.roundup_query_length(1) == 128
    assert pool.roundup_query_length(100) == 128
    assert pool.roundup_query_length(128) == 128
    assert pool.roundup_query_length(129) == 256
    assert pool.roundup_query_length(256) == 256
    assert pool.roundup_query_length(300) == 384


@torch.inference_mode()
def test_graph_cache_stores_and_retrieves_graphs():
    """Test _NARGraphPool graph caching interface."""
    pool = yue2._NARGraphPool()

    # Entries own the graph's persistent inputs and outputs.
    from unittest.mock import Mock

    graph1 = Mock(spec=torch.cuda.CUDAGraph)
    entry = yue2._NARGraphEntry(128, graph1, torch.empty(128, 64), torch.empty(()), torch.empty(128, 64))

    # Initially empty
    assert pool.get_cached_graph(128) is None
    assert pool.get_cached_graph(256) is None

    # Store graphs
    pool.cache_graph(128, entry)

    # Retrieve graphs
    assert pool.get_cached_graph(128) is entry
    assert pool.get_cached_graph(256) is None
    assert pool.get_cached_graph(384) is None


@torch.inference_mode()
def test_velocity_handles_padded_state_input(tiny_model, monkeypatch):
    """Test velocity() correctly handles roundup-padded state_in and returns unpadded output."""
    (chunk,), _ = inputs([(3, 5)])

    # Create a engine with graph_pool_obj to enable roundup
    pool_obj = yue2._NARGraphPool()
    engine = yue2.CachedNAR(tiny_model, chunk, graph_pool_obj=pool_obj)
    # The bucket includes both boundary query tokens.
    expected_roundup_size = pool_obj.roundup_query_length(engine.nar_length)
    assert engine.rounded_query_length == expected_roundup_size

    state = chunk.noise.clone()
    velocity_out = engine.velocity(state, 0.5)

    assert velocity_out.shape == state.shape
    assert velocity_out.shape[0] == len(chunk.noise)


@pytest.mark.parametrize("lengths", [[(5, 4)], [(5, 4), (5, 4)], [(3, 2), (7, 5)], [(7, 2), (3, 5)]])
@torch.inference_mode()
def test_batched_packed_velocity_unpacking(tiny_model, lengths):
    """Packed velocity returns the per-request result at B1 and B>1."""
    chunks, _ = inputs(lengths)

    # Independent velocities
    individual_velocities = []
    for chunk in chunks:
        engine = yue2.CachedNAR(tiny_model, chunk)
        v = engine.velocity(chunk.noise, 0.5)
        individual_velocities.append(v)

    # Batched packed velocity
    engine_batched = batched_nar.BatchedCachedNAR(tiny_model, chunks)
    yue2._drain(engine_batched.prefill_iter())
    packed_input = torch.cat([c.noise for c in chunks])
    times = torch.full((len(chunks),), 0.5)
    packed_output = engine_batched.velocity(packed_input, times)
    unpacked = packed_output.split(engine_batched.lengths)

    # Compare each unpacked result with individual velocity
    for i, (actual, expected) in enumerate(zip(unpacked, individual_velocities)):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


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


@torch.inference_mode()
def test_paged_batch_dummy_rows_use_worker_null_block(tiny_model):
    (chunk,), ((condition_k, condition_v),) = inputs([(5, 4)])
    page_size = 4
    table = torch.tensor([[2, 1, 3]], dtype=torch.int32)
    positions = torch.arange(11)
    pages = table[0, positions // page_size].long()
    offsets = positions % page_size
    layers = [(torch.zeros(4, 4, 2, 8), torch.zeros(4, 4, 2, 8)) for _ in range(2)]
    for index, (keys, values) in enumerate(layers):
        keys[pages[:5], offsets[:5]] = condition_k[index, :5]
        values[pages[:5], offsets[:5]] = condition_v[index, :5]

    def attention(q, k, v, **kwargs):
        return yue2._attention(q, k[pages, offsets], v[pages, offsets], causal=False)

    view = yue2.PagedAcousticKV.bind(layers, table[0].tolist(), 5, 4, attention, 2)
    pool = yue2._NARGraphPool()
    pool.max_num_reqs = 4
    pool.null_block_id = 7
    engine = batched_nar.BatchedCachedNAR(tiny_model, [chunk], paged_views=[view], graph_pool_obj=pool)
    yue2._drain(engine.prefill_iter())
    torch.testing.assert_close(engine.paged_kv.block_table[0, : view.block_table.shape[1]], view.block_table[0])
    assert engine.paged_kv.block_table[0, view.block_table.shape[1] :].tolist() == [7] * (
        engine.paged_kv.block_table.shape[1] - view.block_table.shape[1]
    )
    assert engine.paged_kv.block_table[1:].tolist() == [[7] * engine.paged_kv.block_table.shape[1]] * 3
    assert engine.paged_kv.seqused_k.tolist() == [view.seqused_k.item(), 0, 0, 0]
    assert engine.paged_kv.write_blocks.numel() == pool.roundup_query_length(engine.nar_length)
    assert engine.paged_kv.write_blocks[engine.nar_length :].tolist() == [7] * (
        engine.rounded_query_length - engine.nar_length
    )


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
    queue = ContinuousSynthesisQueue(model, 2, 1, 1024)

    def submit(name, seed):
        queue.submit(
            yue2._RequestState(name, mocker.Mock(seed=seed), prefix_ids=[1], history=[yue2.CODEC_OFFSET + seed] * 3)
        )

    submit("A", 1)
    submit("B", 2)
    stream = queue.stream()
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        queue.pump()
        queue.pump()
        _, packed = queue.packed[False]
        assert packed.graph is not None and packed.graph_pool_obj is None
        rows = {slot.state.request_id: slot for slot in queue.slots}
        survivor = rows["B"]
        reference = yue2.CachedNAR(model, survivor.chunks[0])
        t = torch.tensor(queue._times[2], device=device, dtype=torch.float16)
        expected = survivor.value - reference._velocity(survivor.value, t) * (0.5 / yue2.ODE_STEPS)
        assert not queue.cancel_request("A")
        submit("C", 3)
        stream.synchronize()
        queue.pump()
        newcomer = next(slot for slot in queue.slots if slot.state.request_id == "C")
        assert newcomer.evaluation == 1 and survivor.evaluation == 3
        fresh = yue2.CachedNAR(model, newcomer.chunks[0])
        first_time = torch.tensor(queue._times[0], device=device, dtype=torch.float16)
        fresh_expected = newcomer.value - fresh._velocity(newcomer.value, first_time) * (0.5 / yue2.ODE_STEPS)
        torch.testing.assert_close(newcomer.midpoint, fresh_expected, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(survivor.midpoint, expected, atol=5e-3, rtol=5e-3)


@torch.inference_mode()
def test_cuda_graph_reuses_bucket_across_request_counts(cuda_model):
    """Capture one paged 128-token bucket, then replay it for a different B."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    tiny_model = cuda_model
    device, dtype = tiny_model.vae2llm.weight.device, tiny_model.vae2llm.weight.dtype

    def make_view(frames, blocks, layers):
        def attention(q, k, v, **kwargs):
            return flash_attn_varlen_func(
                q,
                k,
                v,
                max_seqlen_q=128,
                cu_seqlens_q=kwargs["cu_seqlens_q"],
                max_seqlen_k=64,
                seqused_k=kwargs["seqused_k"],
                block_table=kwargs["block_table"],
                causal=False,
                fa_version=2,
            )

        return yue2.PagedAcousticKV.bind(
            layers, blocks, conditioning_length=3, frames=frames, attention=attention, fa_version=2
        )

    block_size = 16
    layers = [
        (
            torch.randn(64, block_size, 2, 8, device=device, dtype=dtype),
            torch.randn(64, block_size, 2, 8, device=device, dtype=dtype),
        )
        for _ in range(2)
    ]
    pool = yue2._NARGraphPool()
    pool.max_num_reqs = 4
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        pool.handle(device)

    def engine_for(lengths, first_page=4):
        chunks = [yue2.Chunk([1, 2, 3], torch.randn(n, 64, device=device, dtype=dtype)) for n in lengths]
        views = [make_view(n, range(first_page + i * 4, first_page + i * 4 + 3), layers) for i, n in enumerate(lengths)]
        engine = batched_nar.BatchedCachedNAR(
            tiny_model, chunks, pool=pool.handle(device), paged_views=views, graph_pool_obj=pool
        )
        yue2._drain(engine.prefill_iter())
        return engine

    # Both layouts have 16 query tokens; replay needs four additional latent frames.
    first = engine_for([2, 2, 2, 2])
    first.velocity(torch.cat([chunk.noise for chunk in first.chunks]), 0.5)
    first.velocity(torch.cat([chunk.noise for chunk in first.chunks]), 0.5)

    second = engine_for([5, 7], first_page=28)
    state = torch.cat([chunk.noise for chunk in second.chunks])
    eager = second._velocity(state, second._graph_timesteps(0.5))[: second.graph_input_length]
    eager_engine = batched_nar.BatchedCachedNAR(
        tiny_model,
        second.chunks,
        paged_views=second.paged_views,
        graph_pool_obj=None,
    )
    yue2._drain(eager_engine.prefill_iter(prepared=second._members))
    independent = eager_engine._velocity(state, eager_engine._graph_timesteps(0.5))
    independent = independent[: eager_engine.graph_input_length]
    actual = second.velocity([chunk.noise for chunk in second.chunks], 0.5)
    bucket = first.rounded_query_length
    torch.testing.assert_close(actual, eager, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(actual, independent, atol=5e-3, rtol=5e-3)
    assert pool.capture_counts.get(bucket) == 1
    assert pool.replay_counts.get(bucket, 0) >= 1
    assert first.pool == pool.pool
    assert second.pool == pool.pool

    third = engine_for([5, 5])
    third_state = torch.cat([chunk.noise for chunk in third.chunks])
    third_eager_engine = batched_nar.BatchedCachedNAR(
        tiny_model,
        third.chunks,
        paged_views=third.paged_views,
        graph_pool_obj=None,
    )
    yue2._drain(third_eager_engine.prefill_iter(prepared=third._members))
    third_independent = third_eager_engine._velocity(third_state, third_eager_engine._graph_timesteps(0.5))[
        : third_eager_engine.graph_input_length
    ]
    third_actual = third.velocity(third_state, 0.5)
    assert torch.isfinite(third_independent).all()
    assert torch.isfinite(third_actual).all()
    torch.testing.assert_close(third_actual, third_independent, atol=5e-3, rtol=5e-3)
    assert pool.capture_counts.get(bucket) == 1
    assert pool.replay_counts.get(bucket, 0) >= 2

    shorter = engine_for([4])
    shorter_state = torch.cat([chunk.noise for chunk in shorter.chunks])
    shorter_eager = shorter._velocity(shorter_state, shorter._graph_timesteps(0.25))[: shorter.graph_input_length]
    shorter_eager_engine = batched_nar.BatchedCachedNAR(
        tiny_model,
        shorter.chunks,
        paged_views=shorter.paged_views,
        graph_pool_obj=None,
    )
    yue2._drain(shorter_eager_engine.prefill_iter(prepared=shorter._members))
    shorter_independent = shorter_eager_engine._velocity(shorter_state, shorter_eager_engine._graph_timesteps(0.25))[
        : shorter_eager_engine.graph_input_length
    ]
    shorter_actual = shorter.velocity(shorter_state, 0.25)
    torch.testing.assert_close(shorter_actual, shorter_eager, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(shorter_actual, shorter_independent, atol=5e-3, rtol=5e-3)
    assert pool.capture_counts.get(bucket) == 1
    assert pool.replay_counts.get(bucket, 0) >= 3

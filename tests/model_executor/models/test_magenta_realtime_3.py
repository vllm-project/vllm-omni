# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRT3 checkpoint, causal state and duplex wire invariants without downloads."""

import asyncio
import io
import sys
import wave
from types import SimpleNamespace

import pybase64 as base64
import pytest
import torch
from torch.nn import functional as F
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.contracts import DuplexFence
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner
from vllm_omni.model_executor.models.magenta_realtime_3 import model_state, mrt3
from vllm_omni.model_executor.models.magenta_realtime_3.codec import Conv, StreamingSpectroStream
from vllm_omni.model_executor.models.magenta_realtime_3.depthformer import Attention, Depthformer, draw, rms, rotate
from vllm_omni.model_executor.models.magenta_realtime_3.duplex import plugin as plugin_module
from vllm_omni.model_executor.models.magenta_realtime_3.duplex.plugin import MagentaRealtime3DuplexPlugin
from vllm_omni.model_executor.models.magenta_realtime_3.model_state import MagentaRT3ModelState
from vllm_omni.model_executor.models.magenta_realtime_3.mrt3 import MagentaRT3ForConditionalGeneration
from vllm_omni.model_executor.models.magenta_realtime_3.weights import Weights
from vllm_omni.transformers_utils.configs.magenta_realtime_3 import MagentaRealtime3Config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_configless_routing_and_checkpoint_geometry(tmp_path):
    from vllm_omni.config.config_factory import StageConfigFactory

    pipeline = resolve_pipeline_config("magenta_realtime_3")
    assert pipeline.model_arch == "MagentaRT3ForConditionalGeneration"
    (tmp_path / "config.json").write_text('{"model_type": "magenta_realtime_3"}')
    assert StageConfigFactory.try_infer_model_type(str(tmp_path), False) == pipeline.model_type
    with torch.device("meta"):
        weights = Weights(torch.float32)
        Depthformer(weights, 2)
        StreamingSpectroStream(weights, 2)
        assert len(weights.targets) == 510
        assert sum(p.numel() for p in weights.parameters()) == 2_368_230_360


def test_strict_loading_and_square_projection_layout():
    weights = Weights(torch.float32)
    packed = weights.pack(["q", "k"], (4, 2, 2), "projection")
    out = weights.bind("out", (4, 2, 2), "output")
    q = torch.arange(16.0).view(4, 2, 2)
    inputs = [("params/q", q), ("params/k", q + 1), ("params/out", q)]
    weights.load(reversed(inputs))
    assert torch.equal(packed[:4], q.flatten(1).t())
    assert torch.equal(packed[4:], q.flatten(1).t() + 1)
    assert torch.equal(out, q.flatten(1))
    with pytest.raises(ValueError, match="Missing"):
        weights.load(inputs[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        weights.load(inputs + inputs)
    with pytest.raises(ValueError, match="Expected"):
        weights.load([("params/q", q.half())])


@pytest.mark.parametrize("dtype, tolerance", [(torch.float32, {}), (torch.bfloat16, {"rtol": 0.02, "atol": 0.02})])
def test_ring_wrap_reorder_and_distance_decay(dtype, tolerance):
    weights = Weights(dtype)
    attn = Attention(weights, "x", 4, 1, 2)
    attn.pre.fill_(1)
    attn.post.fill_(1)
    attn.in_proj.copy_(torch.eye(4).repeat(3, 1))
    attn.out.copy_(torch.eye(4))
    attn.sink.fill_(0.3)
    history: list[list[torch.Tensor]] = [[], []]
    generator = torch.Generator().manual_seed(19)
    for t in range(55):
        slots = torch.tensor([1, 0] if t % 2 else [0, 1]) if t > 1 else torch.tensor([0])
        pos = torch.tensor([len(history[i]) for i in slots])
        x = torch.randn(len(slots), 4, generator=generator).to(dtype)
        angle = pos[:, None, None] * torch.tensor([1.0, 0.01])
        age = (pos[:, None] - torch.arange(51)) % 51
        actual = attn.step(
            x,
            angle.cos(),
            angle.sin(),
            slots=slots,
            index=pos % 51,
            visible=age <= pos[:, None],
            decay=(0.001 + 0.9 ** age.float()).clamp_max(1),
        )
        for i, slot in enumerate(slots):
            h = history[slot]
            h.append(x[i].float())
            values = F.rms_norm(torch.stack(h[-51:]), (4,), eps=1e-6)
            theta = torch.arange(len(h) - len(values), len(h))[:, None] * torch.tensor([1.0, 0.01])
            keys = rotate(values, theta.cos(), theta.sin())
            scores = keys @ keys[-1] / 2
            prob = torch.cat([torch.tensor([0.3]), scores]).softmax(0)[1:]
            prob *= (0.001 + 0.9 ** torch.arange(len(values)).flip(0)).clamp_max(1)
            expected = h[-1] + F.rms_norm(prob @ values, (4,), eps=1e-6)
            assert actual.dtype == dtype
            torch.testing.assert_close(actual[i].float(), expected, **tolerance)
    torch.testing.assert_close(
        rotate(torch.arange(4.0), torch.zeros(2), torch.ones(2)), torch.tensor([-2.0, -3.0, 0.0, 1.0])
    )


def test_bf16_attention_rounds_once_after_distance_decay():
    attn = Attention(Weights(torch.bfloat16), "x", 4, 1, 64)
    attn.pre.fill_(1)
    attn.post.fill_(1)
    attn.in_proj.copy_(torch.eye(4).repeat(3, 1))
    attn.out.copy_(torch.eye(4))
    attn.sink.fill_(-1e9)
    x = torch.randn(64, 4, generator=torch.Generator().manual_seed(19)).bfloat16()
    first = torch.arange(51).expand(64, 51) == 0
    angle = torch.zeros(64, 1, 2)
    slots, index = torch.arange(64), torch.zeros(64, dtype=torch.long)
    decay = torch.full((64, 51), 0.7)
    actual = attn.step(x, angle.cos(), angle.sin(), slots=slots, index=index, visible=first, decay=decay)
    context = (0.7 * attn.cache[:, 0, 1].float()).bfloat16()
    torch.testing.assert_close(actual, x + rms(context.flatten(1), attn.post), rtol=0, atol=0)


@pytest.mark.parametrize("up", [True, False])
def test_stereo_causal_blocks_match_whole_track(up):
    w = Weights(torch.float32)
    conv = Conv(w, "test", 2, 3, (3, 6), (1, 3), up=up)
    kernel = torch.randn(3, 6, 2, 3)
    bias = torch.randn(3)
    w.load([("params/soundstream/test/conv/kernel", kernel), ("params/soundstream/test/conv/bias", bias)])
    x = torch.randn(2, 2, 2, 8, 6)
    result = []
    for i, chunk in enumerate(x.chunk(4, 3)):
        slots = torch.tensor([1, 0] if i % 2 else [0, 1])
        y = conv(chunk[slots].flatten(0, 1), slots, 2).unflatten(0, (2, 2))
        result.append(y[slots])
    full = x.flatten(0, 1)
    if up:
        expected = F.conv_transpose2d(full, kernel.permute(2, 3, 0, 1).flip(2, 3), bias, stride=(1, 3))[:, :, :8, 1:-2]
    else:
        expected = F.conv2d(F.pad(full, (1, 2, 2, 0)), kernel.permute(3, 2, 0, 1), bias, stride=(1, 3))
    torch.testing.assert_close(torch.cat(result, dim=3).flatten(0, 1), expected)


def test_per_row_topk_ties_and_greedy():
    logits = torch.tensor([[1.0, 2.0, 2.0, -1.0]]).repeat(3, 1)
    noise = torch.tensor([[10.0, 0.0, 3.0, 20.0]]).repeat(3, 1)
    ids = draw(logits, torch.tensor([[0.0], [1.0], [1.0]]), torch.tensor([[1], [1], [3]]), noise)
    assert ids.tolist() == [1, 2, 0]
    assert draw(
        logits,
        torch.zeros((3, 1)),
        torch.ones((3, 1), dtype=torch.long),
        torch.full_like(logits, float("inf")),
    ).tolist() == [1, 1, 1]


def _config(**overrides):
    cfg = SimpleNamespace(
        hf_config=MagentaRealtime3Config(),
        dtype=torch.float32,
        quantization=None,
        session_mode="duplex",
        duplex_max_sessions=2,
        enforce_eager=True,
    )
    vars(cfg).update(overrides)
    return SimpleNamespace(
        model_config=cfg,
        speculative_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, async_scheduling=False),
    )


@pytest.mark.parametrize(
    "options, message",
    [
        ({"duplex_max_sessions": 3}, "max_num_seqs"),
        ({"dtype": torch.float16}, "FP32 or BF16"),
        ({"quantization": "fp8"}, "FP32 or BF16"),
        ({"hf_config": MagentaRealtime3Config(hidden_size=256)}, "hidden_size"),
    ],
)
def test_worker_guards_before_allocation(options, message):
    with pytest.raises(ValueError, match=message), torch.device("meta"):
        MagentaRT3ForConditionalGeneration(vllm_config=_config(**options))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_full_frame_geometry_and_state_ownership(dtype):
    with torch.device("meta"):
        model = MagentaRT3ForConditionalGeneration(vllm_config=_config(dtype=dtype))
        assert len(model._weight_targets) == 510
        assert set(model.state_dict()) == set(dict(model.named_parameters()))
        model.codec.prepare()
        hidden, pcm = model._frame(
            torch.zeros(2, 2400, 2), torch.zeros(2, 18), torch.arange(2), torch.arange(2), torch.zeros(2, 12, 1024)
        )
        assert hidden.shape == (2, 3072) and hidden.dtype == dtype
        assert pcm.shape == (2, 1920, 2) and pcm.dtype == torch.int16
        assert {spec.dtype for spec in model.model_local_kv_specs()} == {dtype}
        assert model.lm.temporal[0].attn.cache.dtype == dtype
        for name, (_, path, _, _) in model._weight_targets.items():
            fp32 = any(part in name for part in ("soundstream/", "_norm/", "_ln/", "sink_scalars"))
            assert model.get_parameter(path).dtype == (torch.float32 if fp32 else dtype), name
        buffers = dict(model.named_buffers())
        assert {
            "lm.encoder.0.attn.cache",
            "lm.previous",
            "codec.norms",
            "codec.base.state",
            "codec.tail",
        } <= buffers.keys()
        assert buffers.keys().isdisjoint(model.state_dict())


def test_codec_priming_overlap_and_slot_reset():
    with torch.device("meta"):
        codec = StreamingSpectroStream(Weights(torch.float32), 2)
    codec.to_empty(device="cpu")
    for p in codec.parameters():
        p.zero_()
    codec.levels.copy_(torch.arange(12))
    codec.tail.zero_()
    codec.window.copy_(torch.hann_window(960))
    codec.inverse.copy_(codec.window / (codec.window.square() + codec.window.roll(480).square()))
    codec.prepare()
    slots = torch.arange(2)
    encoded = codec.encode(torch.zeros(2, 2400, 2), slots)
    assert encoded.shape == (2, 8) and not encoded.any()
    codec.out.bias[0] = 1
    codes = torch.zeros(2, 12, dtype=torch.long)
    pcm = codec.decode(codes, slots, torch.tensor([True, False]))
    assert not pcm[0].any() and pcm[1].any()
    assert not codec.tail[0].any() and codec.tail[1].any()
    tail = codec.tail[1].clone()
    codec.out.bias.zero_()
    pcm = codec.decode(codes, slots.flip(0), torch.tensor([False, False]))
    torch.testing.assert_close(pcm[0, :480], (tail.T * 16384 - 0.5).round().short())
    assert not pcm[0, 480:].any() and not pcm[1].any()
    codec.base.state.fill_(1)
    codec.reset(slots[:1])
    assert not codec.base.state[0].any() and codec.base.state[1].all()


@pytest.fixture
def worker(monkeypatch):
    class Codec(torch.nn.Module):
        def __init__(self, w, capacity):
            super().__init__()
            self.tail = torch.zeros(capacity)

        def reset(self, slots):
            self.tail[slots] = 0

    class LM(Codec):
        def __init__(self, w, capacity):
            super().__init__(w, capacity)
            self.head = w.bind("head", (1,))

    monkeypatch.setattr(mrt3, "StreamingSpectroStream", Codec)
    monkeypatch.setattr(mrt3, "Depthformer", LM)
    model = MagentaRT3ForConditionalGeneration(vllm_config=_config())

    def frame(inputs):
        wave, _, slots, offsets, noise = inputs
        assert torch.isfinite(noise).all()
        model.codec.tail[slots] = wave[:, 0, 0]
        model.lm.tail[slots] = offsets.float() + 1
        return wave[:, 0, 0, None].expand(-1, 3072), wave[:, -1920:].short()

    monkeypatch.setattr(model, "_run", frame)
    return model


def _row(request, seq, epoch=0):
    return {
        "req_id": request,
        "duplex": {
            "seq": seq,
            "epoch": epoch,
            "seed": 7,
            "controls": [0] * 17 + [30],
            "payload": {"audio": torch.full((3840,), float(seq)).numpy().tobytes()},
        },
    }


def test_mixed_batch_offsets_priming_epoch_and_recycling(worker):
    assert not worker(None, torch.arange(2), [_row("a", 1), _row("b", 5)]).any()
    assert worker.audio_rows == []
    with pytest.raises(RuntimeError, match="capacity=2.*request=new"):
        worker(None, torch.arange(1), [_row("new", 1)])
    hidden = worker(None, torch.arange(5), [{}, _row("b", 6), _row("a", 2)], [3, 1, 1])
    assert hidden[:, 0].tolist() == [0, 0, 0, 5, 1] and worker.audio_rows == [1, 2]
    assert worker.audio[:, -1, 0].tolist() == [6, 2]
    assert not worker(None, torch.arange(2), [_row("b", 6), _row("a", 1)]).any()
    assert worker.audio is None and worker.sessions["a"].position == 1
    worker(None, torch.arange(1), [_row("a", 1, epoch=1)])
    assert worker.audio is None and worker.sessions["a"].position == 0
    assert worker.codec.tail.tolist() == [0, 5] and worker.lm.tail.tolist() == [0, 1]
    worker(None, torch.arange(1), [_row("a", 10)])
    assert worker.sessions["a"].seq == 1
    worker.on_requests_finished(["b", "b"])
    assert worker.free == [1] and not worker.codec.tail.any() and not worker.lm.tail.any()
    worker(None, torch.arange(1), [_row("c", 1)])
    assert worker.sessions["c"].slot == 1


def test_preempt_resume_and_terminal_release(worker, monkeypatch):
    from vllm_omni.worker.omni_model_runner import GPUModelRunner, OmniGPUModelRunner

    monkeypatch.setattr(GPUModelRunner, "finish_requests", lambda *_: None)
    state = object.__new__(MagentaRT3ModelState)
    state.model = worker
    suspended = []
    state._mtp_state = SimpleNamespace(
        suspend_audio=lambda req, idx: suspended.append((req, idx)), finish_audio=lambda *_: None
    )
    monkeypatch.setattr(state, "remove_request", lambda *_: None)
    runner = object.__new__(OmniGPUModelRunner)
    runner.model_state = state
    runner.model = worker
    runner._mm_rng_state = None
    runner.req_states = SimpleNamespace(req_id_to_index={"a": 1})
    worker(None, torch.arange(1), [_row("a", 1)])
    worker(None, torch.arange(1), [_row("a", 2)])
    session = worker.sessions["a"]
    runner.finish_requests(SimpleNamespace(finished_req_ids=set(), preempted_req_ids={"a"}))
    assert suspended == [("a", 1)] and worker.sessions["a"] is session
    assert worker(None, torch.arange(1), [_row("a", 3)])[0, 0] == 2 and session.position == 2
    runner.req_states.req_id_to_index.clear()
    runner.finish_requests(SimpleNamespace(finished_req_ids={"a"}, preempted_req_ids=set()))
    assert not worker.sessions and len(worker.free) == 2


def test_structured_sampler_warmup_only(worker):
    sampler = model_state.FrameSampler(None, worker)
    batch = SimpleNamespace(req_ids=["_warmup_0_", "_warmup_1_"], num_draft_tokens=0)
    expected = object()
    sampled = sampler.sample_step(None, batch, None, object(), lambda *_: (expected, None, None))
    assert sampled.sampler_output is expected
    batch.req_ids[0] = "live"
    with pytest.raises(ValueError, match="unstructured"):
        sampler.sample_step(None, batch, None, object(), None)


def test_frame_sampler_and_async_snapshot(worker, monkeypatch):
    state = object.__new__(MagentaRT3ModelState)
    state.model = worker
    sampler, _ = state.custom_sampler(None)
    batch = SimpleNamespace(
        num_reqs=2, num_draft_tokens=0, seq_lens=torch.ones(2, dtype=torch.int32), cu_num_logits=None, idx_mapping=None
    )
    reqs = SimpleNamespace(prefill_len=SimpleNamespace(gpu=None))
    monkeypatch.setattr(model_state, "get_num_sampled_and_rejected", lambda ones, *_: (ones, torch.zeros_like(ones)))
    assert state.prepare_streaming_audio_output(batch, reqs, {}) is None
    worker(None, torch.arange(1), [_row("a", 1)])
    hidden = worker(None, torch.arange(2), [{}, _row("a", 2)])
    sampled = sampler.sample_step(hidden, batch, reqs, None, None)
    assert sampled.num_sampled.tolist() == [1, 1] and not sampled.include_hidden_states
    assert sampled.multimodal_outputs["model_outputs"] is worker.audio
    snapshot = state.prepare_streaming_audio_output(batch, reqs, sampled.multimodal_outputs).to_cpu(None, torch.clone)
    worker.audio.zero_()
    first, second = snapshot.get_output()
    assert first is None and second["sr"] == 48000 and second["model_outputs"][-1, 0] == 2
    batch.num_draft_tokens = 1
    with pytest.raises(ValueError, match="unstructured"):
        sampler.sample_step(hidden, batch, reqs, None, None)


def test_append_backlog_rollback_and_stereo_clock():
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    state = plugin.create_session_state()
    buf = state.audio_buffer
    raw = torch.arange(7680, dtype=torch.float32).numpy().tobytes()

    def append(data):
        return buf.prepare_append(
            {"audio": base64.b64encode(data).decode(), "format": "pcm_f32le", "sample_rate_hz": 48000},
            operation_id="a",
            chunk_period_ms=40,
            allow_emit=True,
        )

    with pytest.raises(ValueError, match="stereo"):
        append(raw[:4])
    assert append(raw[:8]) is None
    first = append(raw[8:])
    with pytest.raises(ValueError, match="duplicate"):
        buf.prepare_backlog(operation_id="a", chunk_period_ms=40)
    second = buf.prepare_backlog(operation_id="b", chunk_period_ms=40)
    assert second.payload["channels"] == 2
    assert first.payload["audio"] + second.payload["audio"] == raw
    runner = SimpleNamespace(plugin=plugin, model_state=state)
    assert DuplexSessionRunner._unit_input_us(runner, first.payload, first, None) == 40_000
    first.rollback()
    assert not second.active and buf.pending_byte_count == len(raw)


def test_style_mask_and_live_controls():
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    cfg = DuplexSessionConfig(seed=123, extra_body={"style_tokens": list(range(12)), "role": "bass"})
    runtime = asyncio.run(plugin.prepare_runtime_config(cfg, model_config=None))
    assert runtime["seed"] == 123
    assert runtime["controls"] == [*range(6), *([-1] * 6), 8255, 8280, 8306, 8350, 1.0, 30]
    cfg.extra_body.update(role="drums", style_rvq_levels=12, top_k=1)
    updated = plugin.runtime_config_for_update(cfg, runtime)
    assert updated["controls"][:13] == [*range(12), 8256]
    assert runtime["controls"][-1] == 30
    assert updated["controls"][-1] == 1


@pytest.mark.parametrize(
    "extra", [{"style_tokens": [1024] * 12}, {"guidance": {"role": float("nan")}}, {"top_k": True}, {"role": "voice"}]
)
def test_invalid_controls_rejected_at_admission(extra):
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    with pytest.raises(DuplexRuntimeConfigError):
        asyncio.run(plugin.prepare_runtime_config(DuplexSessionConfig(extra_body=extra), model_config=None))


def test_realtime_output_format_update_is_retained_for_plugin_validation():
    cfg = DuplexSessionConfig.from_realtime(
        {
            "input_audio_format": "pcm_f32le",
            "sample_rate_hz": 48000,
            "output_audio_format": "pcm16",
            "turn_detection": None,
        }
    )
    cfg.apply_realtime_update({"output_audio_format": "g711_ulaw"})
    assert cfg.extra_body["realtime_output_audio_format"] == "g711_ulaw"
    with pytest.raises(DuplexRuntimeConfigError):
        MagentaRealtime3DuplexPlugin(lambda *_: None).runtime_config_for_update(
            cfg, {"seed": 0, "style": [-1] * 12, "instructions": None}
        )


@pytest.mark.parametrize(
    "patch",
    [
        {"audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}},
        {"audio": {"input": {"sample_rate": 24000}}},
        {"input_audio_format": {"type": "audio/pcm_f32le", "rate": 16000}},
        {"input_audio_format": "pcm16", "extra_body": {"realtime_input_audio_format": "pcm_f32le"}},
        {"sample_rate_hz": 24000},
        {"audio": {"output": {"format": {"type": "audio/pcm", "rate": 8000}}}},
        {"output_audio_format": "g711_ulaw", "extra_body": {"realtime_output_audio_format": "pcm16"}},
    ],
)
def test_realtime_formats_are_checked_on_every_update(patch):
    cfg = DuplexSessionConfig.from_realtime(
        {
            "audio": {"input": {"format": {"type": "audio/pcm_f32le", "rate": 48000}}},
            "turn_detection": None,
        }
    )
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    runtime = asyncio.run(plugin.prepare_runtime_config(cfg, model_config=None))
    cfg.apply_realtime_update({"temperature": 0.4})
    assert plugin.runtime_config_for_update(cfg, runtime)["controls"][-2] == 0.4
    cfg.apply_realtime_update(patch)
    with pytest.raises(DuplexRuntimeConfigError):
        plugin.runtime_config_for_update(cfg, runtime)


@pytest.mark.parametrize("when", ["open", "update"])
def test_conflicting_audio_rate_cannot_survive_temperature_update(when):
    from dataclasses import replace

    wire = {"input_audio_format": "pcm_f32le", "sample_rate_hz": 48000, "turn_detection": None}
    conflict = {"sample_rate_hz": 48000, "audio": {"input": {"sample_rate_hz": 24000}}}
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    cfg = DuplexSessionConfig.from_realtime(wire)
    runtime = asyncio.run(plugin.prepare_runtime_config(cfg, model_config=None))
    with pytest.raises(DuplexRuntimeConfigError, match="48000"):
        if when == "open":
            candidate = DuplexSessionConfig.from_realtime(wire | conflict)
            asyncio.run(plugin.prepare_runtime_config(candidate, model_config=None))
        else:
            candidate = replace(cfg, extra_body=dict(cfg.extra_body))
            candidate.apply_realtime_update(conflict)
            plugin.runtime_config_for_update(candidate, runtime)
    cfg.apply_realtime_update({"temperature": 0.4})
    assert plugin.runtime_config_for_update(cfg, runtime)["controls"][-2] == 0.4


@pytest.mark.parametrize("when", ["open", "update"])
def test_projected_defaults_ignore_spoofed_audio(when):
    from vllm_omni.engine.duplex.realtime_events import RealtimeProjectionState, realtime_session_payload
    from vllm_omni.engine.duplex.session.engine_session import DuplexEngineSession
    from vllm_omni.protocol.duplex import RealtimeInputDefaults
    from vllm_omni.protocol.realtime.audio_input import decode_audio_append

    wire = {"input_audio_format": "pcm_f32le", "sample_rate_hz": 48000, "turn_detection": None}
    spoof = {"extra_body": {"realtime_audio": {"input": {"sample_rate_hz": 24000}}}}
    cfg = DuplexSessionConfig.from_realtime(wire | spoof if when == "open" else wire)
    if when == "update":
        cfg.apply_realtime_update(spoof)
    session = DuplexEngineSession(session_id="s", config=cfg)
    defaults = RealtimeInputDefaults().with_session_payload(wire)
    projection = RealtimeProjectionState(session_id="s", defaults=defaults)
    accepted = realtime_session_payload(projection, session.as_public_dict())
    audio = base64.b64encode(bytes(15360)).decode()
    append = decode_audio_append({"audio": audio}, defaults=defaults.with_session_payload(accepted))
    assert (append.format, append.sample_rate_hz) == ("pcm_f32le", 48000)


def test_realtime_input_format_is_checked_before_style_loading():
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    cfg = DuplexSessionConfig(
        extra_body={"realtime_session_payload": {"input_audio_format": "pcm16", "sample_rate_hz": 48000}}
    )
    with pytest.raises(DuplexRuntimeConfigError, match="pcm_f32le"):
        asyncio.run(plugin.prepare_runtime_config(cfg, model_config=None))


def test_musiccoca_uses_stage_cache_and_revision(monkeypatch, tmp_path):
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    plugin.configure_resolved_stages(
        [SimpleNamespace(load_config=SimpleNamespace(download_dir=str(tmp_path)))], local_full_pipeline=True
    )
    calls = []

    def resource(model, name, revision, cache_dir):
        calls.append((model, name, revision, cache_dir))
        return tmp_path / name

    encoder = SimpleNamespace(embed=lambda prompt, use_mapper: prompt, tokenize=lambda _: torch.arange(12))
    monkeypatch.setattr(plugin_module, "resource", resource)
    monkeypatch.setitem(
        sys.modules,
        "magenta_rt",
        SimpleNamespace(audio=None, musiccoca=SimpleNamespace(MusicCoCa=lambda resource_dir: encoder)),
    )
    cfg = DuplexSessionConfig(instructions="funk")
    runtime = asyncio.run(
        plugin.prepare_runtime_config(cfg, model_config=SimpleNamespace(model="mrt3", revision="rev"))
    )
    assert runtime["style"] == list(range(12))
    assert len(calls) == 4 and all((m, r, d) == ("mrt3", "rev", str(tmp_path)) for m, _, r, d in calls)


def test_append_plan_and_sampler_defaults():
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    runtime = asyncio.run(plugin.prepare_runtime_config(DuplexSessionConfig(seed=9), model_config=None))
    original = SamplingParams(max_tokens=16)
    (params,) = plugin.configure_sampling_params(runtime_config=runtime, defaults=(original,))
    assert original.max_tokens == 16 and params.max_tokens == 1 and not params.detokenize
    assert params.output_kind == RequestOutputKind.DELTA
    unit = plugin.silence_unit_payload()
    plan = plugin.plan_append(
        request_id="r",
        fence=DuplexFence("s", epoch=2),
        runtime_config=runtime,
        seq=4,
        payload=unit,
        session_config={},
        turn_seq=0,
        final=False,
        sampling_params=params,
    )
    buf = plan.prompt["model_intermediate_buffer"]["duplex"]
    assert (buf["epoch"], buf["seq"], buf["seed"]) == (2, 4, 9)
    assert buf["payload"]["audio"] == bytes(15360)


@pytest.mark.parametrize("fmt", ["pcm", "wav"])
def test_delta_is_interleaved_and_counted_per_channel(fmt):
    plane = MagentaRealtime3DuplexPlugin(lambda *_: None).data_plane
    x = torch.arange(3840, dtype=torch.int16).reshape(-1, 2)
    req = SimpleNamespace(request_id="r", multimodal_output={"audio": [x, -x]})
    (event,) = plane.project({"data_plane_outputs": [req]}, context=DuplexDataPlaneContext(response_format=fmt))
    assert event["audio_duration_ms"] == 80
    raw = base64.b64decode(event["audio_data"])
    if fmt == "wav":
        with wave.open(io.BytesIO(raw)) as wav:
            assert (wav.getnchannels(), wav.getframerate()) == (2, 48000)
            raw = wav.readframes(wav.getnframes())
    assert raw == torch.cat([x, -x]).numpy().tobytes()

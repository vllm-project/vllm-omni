# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MRT3 checkpoint, causal state and duplex wire invariants without downloads."""

import asyncio
import io
import wave
from types import SimpleNamespace

import pybase64 as base64
import pytest
import torch
from torch.nn import functional as F

from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import DuplexDataPlaneContext, DuplexRuntimeConfigError
from vllm_omni.engine.duplex.session.runner import DuplexSessionRunner
from vllm_omni.model_executor.models.magenta_realtime_3.codec import Conv, StreamingSpectroStream
from vllm_omni.model_executor.models.magenta_realtime_3.depthformer import Attention, Depthformer, draw, rotate
from vllm_omni.model_executor.models.magenta_realtime_3.duplex.plugin import MagentaRealtime3DuplexPlugin
from vllm_omni.model_executor.models.magenta_realtime_3.mrt3 import MagentaRT3ForConditionalGeneration
from vllm_omni.model_executor.models.magenta_realtime_3.weights import Weights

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


def test_ring_wrap_reorder_and_distance_decay():
    weights = Weights(torch.float32)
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
        x = torch.randn(len(slots), 4, generator=generator)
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
            h.append(x[i])
            values = F.rms_norm(torch.stack(h[-51:]), (4,), eps=1e-6)
            theta = torch.arange(len(h) - len(values), len(h))[:, None] * torch.tensor([1.0, 0.01])
            keys = rotate(values, theta.cos(), theta.sin())
            scores = keys @ keys[-1] / 2
            prob = torch.cat([torch.tensor([0.3]), scores]).softmax(0)[1:]
            prob *= (0.001 + 0.9 ** torch.arange(len(values)).flip(0)).clamp_max(1)
            expected = x[i] + F.rms_norm(prob @ values, (4,), eps=1e-6)
            torch.testing.assert_close(actual[i], expected)
    torch.testing.assert_close(
        rotate(torch.arange(4.0), torch.zeros(2), torch.ones(2)), torch.tensor([-2.0, -3.0, 0.0, 1.0])
    )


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


def test_capacity_guard_and_token_offsets():
    model = object.__new__(MagentaRT3ForConditionalGeneration)
    model.capacity = 1
    model.free = []
    model.sessions = {"existing": object()}
    with pytest.raises(RuntimeError, match="capacity=1.*request=new"):
        model._allocate_slot("new")
    assert model._token_offset([2, 1, 3], 2) == 3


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
    second = buf.prepare_backlog(operation_id="b", chunk_period_ms=40)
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


def test_realtime_input_format_is_checked_before_style_loading():
    plugin = MagentaRealtime3DuplexPlugin(lambda *_: None)
    cfg = DuplexSessionConfig(
        extra_body={"realtime_session_payload": {"input_audio_format": "pcm16", "sample_rate_hz": 48000}}
    )
    with pytest.raises(DuplexRuntimeConfigError, match="pcm_f32le"):
        asyncio.run(plugin.prepare_runtime_config(cfg, model_config=None))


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

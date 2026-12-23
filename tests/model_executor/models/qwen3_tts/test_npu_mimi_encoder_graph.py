# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch
from transformers.models.mimi.modeling_mimi import MimiEuclideanCodebook

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.qwen3_tts.test_mimi_encoder_graph import tiny_mimi
from vllm_omni.platforms.npu.layers.mimi_encoder_graph import NPUMimiEncoderGraphRunner, run_transformer_layers

pytestmark = [pytest.mark.core_model]


class Replay:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.calls = 0

    def replay(self):
        self.calls += 1
        self.y.copy_(self.x.cumsum(1))


def setup():
    def causal(x, **kw):
        assert kw == dict(past_key_values=None, use_cache=False, return_dict=True)
        return (x.cumsum(1),)

    def front(x, padding_cache):
        assert padding_cache is None
        return x.expand(-1, 8, -1)

    def down(x, padding_cache):
        assert padding_cache is None
        return x[..., -1:]

    def quantize(x, num_quantizers):
        return x[:, :num_quantizers].transpose(0, 1)

    g = object.__new__(NPUMimiEncoderGraphRunner)
    g.model = SimpleNamespace(quantizer=SimpleNamespace(encode=quantize))
    g.stages = front, causal, down
    g.buffers = {}
    for n in [1, 4]:
        x = torch.full((n, 192, 8), float("nan"))
        y = torch.empty_like(x)
        g.buffers[n] = Replay(x, y), x, y
    return g


@pytest.mark.parametrize("n,t", [(1, 1), (2, 95), (3, 190), (4, 192), (5, 100), (1, 193)])
@pytest.mark.cpu
def test_trim_before_downsample(n, t):
    runner = setup()
    values = torch.arange(n * t, dtype=torch.float).reshape(n, 1, t)
    expected = values.cumsum(-1)[..., -1:].expand(-1, 3, -1)
    torch.testing.assert_close(runner.encode(values, 3), expected)
    assert sum(b[0].calls for b in runner.buffers.values()) == int(n <= 4 and t <= 192)


@pytest.mark.cpu
def test_replay_clears_unused_rows_and_time():
    g = setup()
    g.encode(torch.ones(4, 1, 192), 3)
    actual = g.encode(torch.full((2, 1, 79), 2.0), 3)
    torch.testing.assert_close(actual, torch.full((2, 3, 1), 158.0))
    replay, x, _ = g.buffers[4]
    assert replay.calls == 2 and not x[2:].any() and not x[:, 79:].any()


@pytest.mark.parametrize("tuple_output", [False, True])
@pytest.mark.cpu
def test_transformer_prefix(tuple_output):
    def layer(x, *, attention_mask, position_ids, past_key_values, position_embeddings):
        assert past_key_values is None and position_ids is pos and position_embeddings is pos
        y = torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=attention_mask)
        return (y,) if tuple_output else y

    transformer = SimpleNamespace(rotary_emb=lambda x, p: p, layers=[layer, layer])
    data = torch.randn(4, 192, 4)
    outs = []
    for n, t in [(2, 87), (4, 192)]:
        pos = torch.arange(t)[None]
        relative = pos.T - pos
        mask = (relative >= 0) & (relative < 40)
        outs.append(run_transformer_layers(transformer, data[:n, :t], pos, mask))
    torch.testing.assert_close(outs[0], outs[1][:2, :87], atol=2e-5, rtol=1e-5)


@torch.inference_mode()
@pytest.mark.cpu
def test_reject_after_rebind(monkeypatch):
    runner = setup()
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(current_stream=lambda device: 1, is_current_stream_capturing=lambda: False),
        raising=False,
    )
    runner.stream = 1
    runner.device = torch.device("cpu")
    transformer = torch.nn.Linear(8, 8).bfloat16().eval()
    transformer.register_buffer("buffer", torch.ones(2))
    runner.stages = None, transformer, None
    model = runner.model
    model.training = False
    model.encoder_stages = lambda: runner.stages
    runner.saved = tuple((p, p.data_ptr(), p.dtype, p.device) for p in runner.bindings())
    values = torch.zeros(1, 1, 8, dtype=torch.bfloat16)
    assert runner.can_replay(values)
    runner.stream = 2
    assert not runner.can_replay(values)
    runner.stream = 1
    assert not runner.can_replay(values.float())
    original = transformer.buffer
    transformer.buffer = original.clone()
    assert not runner.can_replay(values)
    transformer.buffer = original
    transformer.weight = torch.nn.Parameter(transformer.weight.detach())
    assert not runner.can_replay(values)


@pytest.mark.parametrize("mode", ["training", "stream", "attention", "rope", "causal", "cpu", "missing_api", "nested"])
@pytest.mark.cpu
def test_unsupported_encoder_falls_back(mode, monkeypatch):
    cfg = SimpleNamespace(
        use_streaming=mode == "stream",
        _attn_implementation="eager" if mode == "attention" else "sdpa",
        rope_parameters={"rope_type": "dynamic" if mode == "rope" else "default"},
    )
    transformer = torch.nn.Linear(2, 2).eval().bfloat16()
    transformer.config = cfg
    transformer.layers = [SimpleNamespace(self_attn=SimpleNamespace(is_causal=mode != "causal"))]
    model = SimpleNamespace(training=mode == "training", encoder_stages=lambda: (None, transformer, object()))
    if mode in ("missing_api", "nested"):
        param = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)
        monkeypatch.setattr(transformer, "parameters", lambda: iter([param]))
        npu = SimpleNamespace(is_current_stream_capturing=lambda: mode == "nested")
        if mode == "nested":
            npu.NPUGraph = npu.graph = npu.synchronize = None
        monkeypatch.setattr(torch, "npu", npu, raising=False)
    assert NPUMimiEncoderGraphRunner.capture(model) is None


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu),
        pytest.param("npu", marks=hardware_marks(res={"npu": "A3"})),
    ],
)
@torch.inference_mode()
def test_mimi_codes_match_eager(device: str) -> None:
    if device == "npu":
        pytest.importorskip("torch_npu")
    torch.manual_seed(42)
    encoder = tiny_mimi()
    for book in encoder.quantizer.modules():
        if isinstance(book, MimiEuclideanCodebook):
            book.cluster_usage.fill_(1)
            book.embed_sum.normal_()
    encoder.to(device=device, dtype=torch.bfloat16)
    shapes = [(5, 95), (1, 193)]
    if device == "npu":
        runner = NPUMimiEncoderGraphRunner.capture(encoder)
        assert runner is not None
        shapes.extend([(1, 87), (4, 192), (2, 95)])
    else:
        runner = object.__new__(NPUMimiEncoderGraphRunner)
        runner.model = encoder
        runner.stages = encoder.encoder_stages()
        runner.buffers = {}
        runner.constants = {}
    try:
        for batch, frames in shapes:
            values = torch.randn(batch, 1, frames * 16 - 1).to(device=device, dtype=torch.bfloat16)
            expected = encoder.encode(input_values=values, num_quantizers=3, return_dict=True).audio_codes[:, :3]
            if device == "npu":
                assert runner.can_replay(values) == (batch <= 4)
            actual = runner.encode(values, 3)
            assert (expected[..., 1:] != expected[..., :-1]).any()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        runner.close()

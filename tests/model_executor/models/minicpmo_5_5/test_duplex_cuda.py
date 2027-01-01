# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import SpokenHistory, UnitSampler, _penalize
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs

pytestmark = [pytest.mark.core_model, pytest.mark.nvidia_only]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_camera_replay_uploads_pinned_pixels_directly(monkeypatch):
    from PIL import Image

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import prepare_frame

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker.device = torch.device("cuda")
    graphs = UnitGraphs("camera upload", 2)
    worker._camera_graphs = graphs

    def prepare(size, left, right, *, grid=True):
        image = Image.new("RGB", size, left)
        image.paste(right, (size[0] // 2, 0, *size))
        frame = prepare_frame(image, pinned_bytes=True)
        assert ("camera_grid" in frame) == grid
        assert frame["pixel_values"][0][0].is_pinned()
        return frame, prepare_frame(image)["pixel_values"][0][0]

    def upload(pair):
        frame, expected = pair
        result = worker._upload_camera_frame(frame)["pixel_values"][0][0]
        assert torch.equal(result.cpu(), expected)
        return result

    a = prepare((640, 480), "red", "blue")
    b = prepare((640, 480), "blue", "red")
    c = prepare((448, 448), "green", "yellow")
    d = prepare((448, 448), "yellow", "green")
    for pair in (a, b, a):
        upload(pair)
    (entry,) = graphs._graphs.values()
    replay = entry.run
    sources = []

    def record(args):
        sources.append(args[0])
        return replay(args)

    monkeypatch.setattr(entry, "run", record)
    first = upload(a)
    for pair in (b, a, b, c, d, c, d, a, b):
        result = upload(pair)
        assert first.data_ptr() != result.data_ptr()
        assert torch.equal(first.cpu(), a[1])
    assert len(graphs._graphs) == 2
    for source, (frame, _) in zip(sources, (a, b, a, b, a, b), strict=True):
        assert source is frame["pixel_values"][0][0]

    non_grid = prepare((1280, 960), "red", "blue", grid=False)
    lut = worker._camera_lut

    class CheckedLUT:
        device = lut.device

        def __getitem__(self, indices):
            assert indices.device == lut.device
            return lut[indices]

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_camera_lut", CheckedLUT())
        fallback = upload(non_grid)
    worker._camera_graphs = None
    assert torch.equal(fallback, upload(non_grid))


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_sampling_graph_preserves_draws_on_device():
    graphs = UnitGraphs("sampling test", 1)
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    options = DuplexOptions()
    rng = torch.Generator(device="cuda").manual_seed(9)
    eager = torch.Generator(device="cuda").manual_seed(42)
    replay = torch.Generator(device="cuda").manual_seed(42)
    for i in range(6):
        logits = torch.randn(248168, dtype=torch.bfloat16, device="cuda", generator=rng)
        logits[sampler.chunk_eos] = -torch.inf
        history = [4, 5, 6, 100 + i]
        token = sampler.text(logits, options, history, (), eager)
        assert sampler.text(logits, options, history, (), replay, graphs) == token
        assert torch.equal(eager.get_state(), replay.get_state())
    assert len(graphs._graphs) == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_camera_replay_after_bicubic_filter_eviction():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import _bicubic_axis

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker.device = torch.device("cuda")
    worker._camera_graphs = UnitGraphs("camera test", 1)
    grid = (4, 6)

    def upload(pixels):
        frame = {"pixel_values": [[pixels]], "camera_grid": grid, "tgt_sizes": [torch.tensor([grid])]}
        return worker._upload_camera_frame(frame)["pixel_values"][0][0]

    original = torch.arange(80 * 112 * 3).byte().reshape(80, 112, 3)
    for _ in range(3):
        upload(original)
    (replay,) = worker._camera_graphs._graphs.values()
    assert len(replay.inputs) == 5
    for size in range(120, 160):
        _bicubic_axis(size, 84, replay.inputs[0].device)
    changed = original.flip(0)
    actual = upload(changed)
    worker._camera_graphs = None
    expected = upload(changed)
    assert torch.equal(actual, expected)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_prefill_graph_distinguishes_padding_alias_from_absent_mask():
    from vllm.forward_context import ForwardContext, get_forward_context, override_forward_context

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.prefill import (
        FlashAttentionMetadata,
        GDNAttentionMetadata,
        PrefillGraphs,
    )

    graphs = PrefillGraphs(256)
    embeds = torch.ones(2, 4, device="cuda")
    positions = torch.arange(2, device="cuda")
    padding = torch.tensor([False, True], device="cuda")
    flash = FlashAttentionMetadata(
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=2,
        max_dcp_context_kv_len=0,
        query_start_loc=torch.tensor([0, 2], device="cuda"),
        seq_lens=torch.tensor([2], device="cuda"),
        block_table=torch.zeros(1, 1, device="cuda"),
        slot_mapping=positions,
    )
    gdn = GDNAttentionMetadata(
        num_prefills=1,
        num_prefill_tokens=2,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=2,
        has_initial_state=padding,
    )
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={"attn": flash, "gdn": gdn}, slot_mapping={})

    def model(*, input_ids, positions, inputs_embeds):
        mask = get_forward_context().is_padding
        return inputs_embeds + 1 if mask is None else inputs_embeds.masked_fill(mask[:, None], 0)

    with override_forward_context(ctx):
        for _ in range(3):
            graphs.run(model, embeds, positions)
        ctx.is_padding = padding
        for _ in range(3):
            actual = graphs.run(model, embeds, positions)
            torch.testing.assert_close(actual, embeds.masked_fill(padding[:, None], 0))
        assert len(graphs.graphs._graphs) == 2
        padding.logical_not_()
        actual = graphs.run(model, embeds, positions)
        torch.testing.assert_close(actual, embeds.masked_fill(padding[:, None], 0))
        ctx.is_padding = None
        torch.testing.assert_close(graphs.run(model, embeds, positions), embeds + 1)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_unit_graphs_cuda_shared_pool_and_stream_isolation():
    graphs = UnitGraphs("cuda unit test", 4)
    x = torch.arange(16, dtype=torch.float32, device="cuda")
    y = torch.arange(32, dtype=torch.float32, device="cuda")

    def scale(t, factor):
        return (t * factor + 1.0,)

    for step in range(4):
        src = x + step
        (out,) = graphs.run("a", lambda t: scale(t, 2.0), src)
        torch.testing.assert_close(out, src * 2.0 + 1.0)
    pool_after_first = graphs._pool
    assert pool_after_first is not None and len(graphs._graphs) == 1

    for step in range(4):
        src = y + step
        (out,) = graphs.run("b", lambda t: scale(t, 3.0), src)
        torch.testing.assert_close(out, src * 3.0 + 1.0)
    assert graphs._pool is pool_after_first and len(graphs._graphs) == 2

    for step in range(2):
        graphs.run("fail", lambda t: (t + 1.0,), x)
    with pytest.raises(ValueError, match="boom"):
        graphs.run("fail", lambda t: (_ for _ in ()).throw(ValueError("boom")), x)
    assert not graphs._capture_disabled
    (replayed,) = graphs.run("a", lambda t: scale(t, 2.0), x + 10.0)
    torch.testing.assert_close(replayed, (x + 10.0) * 2.0 + 1.0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_vision_graph_captures_and_replays_with_cpu_merger_sizes():
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import encode_uniform_frames

    class _FakeEmbeddings(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embedding = torch.nn.Conv2d(3, 8, kernel_size=14, stride=14, bias=False)

        def forward(self, batch, *, patch_attention_mask, tgt_sizes):
            assert tgt_sizes.is_cuda
            projected = self.patch_embedding(batch).flatten(2).transpose(1, 2)
            pos = (tgt_sizes[:, :1] + tgt_sizes[:, 1:]).to(projected.dtype).unsqueeze(-1) * 0.01
            return projected + pos * patch_attention_mask.transpose(1, 2).to(projected.dtype)

    class _FakeViTMerger(torch.nn.Module):
        window_kernel_size = (2, 2)

        def __init__(self):
            super().__init__()
            self.layer_norm1 = torch.nn.LayerNorm(8)
            self.down = torch.nn.Linear(32, 8)

        def _apply_window_attention(self, x, h, w):
            return x * 0.5

        def _apply_mlp_downsample(self, x, h, w):
            return self.down(x.view(h // 2, 2, w // 2, 2, 8).permute(0, 2, 1, 3, 4).reshape(-1, 32))

    class _FakeMerger(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(32, 6)

        def forward(self, hidden_states, tgt_sizes):
            out = []
            for b in range(len(tgt_sizes)):
                h, w = tgt_sizes[b].tolist()
                hs = hidden_states[b, : h * w].reshape(h // 2, 2, w // 2, 2, -1)
                hs = hs.permute(0, 2, 1, 3, 4).reshape((h // 2) * (w // 2), -1)
                out.append(self.proj(hs))
            return out

    torch.manual_seed(7)
    embeddings = _FakeEmbeddings().cuda().bfloat16()
    vit_merger = _FakeViTMerger().cuda().bfloat16()
    merger = _FakeMerger().cuda().bfloat16()
    model = SimpleNamespace(
        config=SimpleNamespace(insert_layer_id=0),
        vpm=SimpleNamespace(
            embeddings=embeddings,
            encoder=SimpleNamespace(layers=[object(), object()]),
            post_layernorm=torch.nn.LayerNorm(8).cuda().bfloat16(),
        ),
        vit_merger=vit_merger,
        _run_vpm_layers=lambda layers, x, mask, varlen: x + 0.25,
        merger=merger,
    )
    graphs = UnitGraphs("vision cuda test", 2)
    sizes = torch.tensor([[4, 4], [4, 4]], dtype=torch.long)
    rng = torch.Generator(device="cuda").manual_seed(11)

    for step in range(4):
        frames = [torch.randn((3, 14, 14 * 16), dtype=torch.float32, device="cuda", generator=rng) for _ in range(2)]
        actual = encode_uniform_frames(model, frames, sizes, graphs)
        assert actual is not None and len(actual) == 2
        if step == 3:
            assert len(graphs._graphs) == 1
            eager = encode_uniform_frames(model, frames, sizes, UnitGraphs("eager ref", 0))
            assert eager is not None
            for got, want in zip(actual, eager, strict=True):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_spoken_history_device_change():
    options = DuplexOptions(repetition_window_size=2, repetition_penalty=2)
    state = SimpleNamespace(options=options, generated_tokens=[1, 2, 3])
    cpu = SpokenHistory.for_session(state, torch.ones(5))
    logits = torch.ones(5, device="cuda")
    _penalize(logits, cpu, options)
    assert logits.tolist() == [1, 1, 0.5, 0.5, 1]
    rebuilt = SpokenHistory.for_session(state, logits)
    assert rebuilt is not cpu
    assert rebuilt.ids.device == logits.device
    assert rebuilt.ids.tolist() == [2, 3]
    rebuilt.append(4)
    assert sorted(rebuilt.ids.tolist()) == [3, 4]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_spoken_history_preserves_draws_on_device():
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    options = DuplexOptions(repetition_window_size=3, top_k=5)
    logits = torch.arange(12, device="cuda", dtype=torch.bfloat16)
    history = SpokenHistory([], 3, logits)
    reference = torch.Generator(device="cuda").manual_seed(42)
    cached = torch.Generator(device="cuda").manual_seed(42)
    tokens = []
    for token in [11, 10, 11, 9, 8, 8, 7, 11]:
        tokens.append(token)
        history.append(token)
        expected = sampler.text(logits, options, tokens, (), reference)
        assert sampler.text(logits, options, history, (), cached) == expected
        assert torch.equal(reference.get_state(), cached.get_state())


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_listen_speak_host_copy_matches_cuda_full_head():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.projection import project_pair

    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    options = DuplexOptions(ls_speak_threshold=0.3)
    rng = torch.Generator(device="cuda").manual_seed(13382)
    weight = torch.randn(256, 2048, generator=rng, device="cuda", dtype=torch.bfloat16)
    for batch in (1, 2, 8):
        hidden = weight[:2].repeat((batch + 1) // 2, 1)[:batch].clone()
        result = project_pair(hidden, weight, 0, [0.3] * batch)
        assert result is not None
        pair, host = result
        assert pair.is_cuda and host.device.type == "cpu"
        ref = torch.nn.functional.linear(hidden, weight)[:, :2]
        assert [sampler.binary_decision(row, options) for row in host] == [
            sampler.binary_decision(row, options) for row in ref
        ]
        hidden[-1].zero_()
        assert project_pair(hidden, weight, 0, [0.5] * batch) is None

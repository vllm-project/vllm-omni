# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs

pytestmark = [pytest.mark.core_model, pytest.mark.nvidia_only]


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


@hardware_test(res={"cuda": "L4"}, num_cards=2)
def test_split_encoder_placement_audio_graph_and_handoff_two_gpu():
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.epd import (
        EncoderLookahead,
        move_encoders_to_device,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import MiniCPMO45Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
        StreamingAudioChunk,
        StreamingAudioGraphEncoder,
    )
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

    if torch.accelerator.device_count() < 2:
        pytest.skip("requires at least two CUDA devices")

    decoder_dev = torch.device("cuda:0")
    encoder_dev = torch.device("cuda:1")

    class _ToyLayer(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.self_attn_layer_norm = torch.nn.LayerNorm(dim)
            self.self_attn = torch.nn.Module()
            self.self_attn.scaling = dim**-0.5
            self.self_attn.q_proj = torch.nn.Linear(dim, dim)
            self.self_attn.k_proj = torch.nn.Linear(dim, dim)
            self.self_attn.v_proj = torch.nn.Linear(dim, dim)
            self.self_attn.out_proj = torch.nn.Linear(dim, dim)
            self.final_layer_norm = torch.nn.LayerNorm(dim)
            self.fc1 = torch.nn.Linear(dim, dim)
            self.fc2 = torch.nn.Linear(dim, dim)
            self.activation_fn = torch.nn.functional.gelu

    class _ToyWhisper(torch.nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.config = SimpleNamespace(
                d_model=dim,
                encoder_attention_heads=2,
                num_mel_bins=8,
                _attn_implementation="sdpa",
            )
            self.conv1 = torch.nn.Conv1d(8, dim, kernel_size=3, padding=1)
            self.conv2 = torch.nn.Conv1d(dim, dim, kernel_size=3, stride=2, padding=1)
            self.embed_positions = torch.nn.Embedding(128, dim)
            self.layers = torch.nn.ModuleList([_ToyLayer(dim)])
            self.layer_norm = torch.nn.LayerNorm(dim)

    class _ToyThinker(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Linear(16, 16)
            self.vpm = torch.nn.Linear(4, 16)
            self.apm = _ToyWhisper(16)
            self.audio_projection_layer = torch.nn.Linear(16, 16)
            self.audio_avg_pooler = torch.nn.AvgPool1d(2)

    torch.manual_seed(0)
    thinker = _ToyThinker().to(device=decoder_dev, dtype=torch.bfloat16)
    move_encoders_to_device(
        thinker,
        ("vpm", "apm", "audio_projection_layer", "audio_avg_pooler"),
        decoder_prefix="language_model.",
        decoder_device=decoder_dev,
        encoder_device=encoder_dev,
        label="MiniCPM-o test",
    )
    assert next(thinker.language_model.parameters()).device == decoder_dev
    assert thinker.apm.conv1.weight.device == encoder_dev

    with torch.cuda.stream(torch.cuda.current_stream(encoder_dev)):
        graph_encoder = StreamingAudioGraphEncoder(
            thinker.apm,
            thinker.audio_projection_layer,
            thinker.audio_avg_pooler,
            unit_frames=16,
            pool_step=2,
            batch_sizes=(1,),
            cache_buckets=(0, 8),
            isolated_pool=True,
        )
        graph_encoder.capture()

    helper = MiniCPMO55Stage0DuplexRuntime.__new__(MiniCPMO55Stage0DuplexRuntime)
    helper.decoder_device = decoder_dev
    helper.encoder_device = encoder_dev
    helper.device = str(encoder_dev)
    helper._silent_prefix = None
    helper._pinned_camera_bytes = False
    helper._batched_audio_encoder_fn = graph_encoder.encode
    helper.thinker = thinker

    mel = torch.randn((1, 8, 16), dtype=torch.bfloat16)
    state = SimpleNamespace(audio_past_key_values=None)
    helper._batched_audio_chunk = lambda req, *, native_cache=False: StreamingAudioChunk(
        mel, req.state.audio_past_key_values, prefix_extra_frames=2, suffix_extra_frames=2
    )

    with torch.cuda.stream(torch.cuda.current_stream(decoder_dev)):
        (embed,) = MiniCPMO45Stage0DuplexRuntime._stage_audio_embeddings_batch(
            helper, [SimpleNamespace(state=state, batch_feature=None)]
        )
        assert embed is not None and embed.device == decoder_dev
        assert state.audio_past_key_values is not None
        assert state.audio_past_key_values._buffer.device == encoder_dev

        helper.stage_model = SimpleNamespace(_minicpmo45_duplex_request_session_map=lambda: {"r": "session"})
        helper.sessions = {"session": state}
        helper._streaming_audio_feature = lambda *args: mel
        state.session_id = "session"
        state.encoder_error = None
        state.streaming_processor = SimpleNamespace(get_streaming_chunk_size=lambda: 1)
        state.audio_encoder_chunk_idx = 1
        state.prepared_append_identity = state.attempted_append_identity = (1, 1)
        payload = {"audio": "AACAPw=="}
        waveform = helper._decode_audio_payload(payload)
        state.audio_buffer = waveform[:0]
        duplex = dict(session_id="session", data_plane=True, epoch=1, seq=2, payload=payload)
        lookahead = EncoderLookahead(helper, limit=1)
        lookahead.select([("r", {"duplex": duplex})])
        lookahead.launch()
        result = lookahead.consume(state, (1, 2), waveform)
        assert result is not None and result[0] == 1
        assert result[1].device == decoder_dev and not lookahead.pending
        assert state.audio_past_key_values._buffer.device == encoder_dev
        assert state.audio_past_key_values.length == 2 * graph_encoder.unit_length

        reference = SimpleNamespace(state=SimpleNamespace(audio_past_key_values=None), batch_feature=mel)
        helper._stage_audio_embeddings_batch([reference])
        (expected,) = helper._stage_audio_embeddings_batch([reference])
        torch.testing.assert_close(result[1], expected, rtol=0, atol=0)

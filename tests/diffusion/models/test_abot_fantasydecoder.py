# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local cache validation and upstream streaming parity."""

from types import SimpleNamespace

import pytest
import torch

import benchmarks.diffusion.abot_fantasydecoder as bench_mod
from benchmarks.diffusion.abot_fantasydecoder import (
    internal_groups,
    make_wan_stats,
    parse_arrivals,
    prepare_wan_chunk,
    resolve_arrivals,
)
from vllm_omni.diffusion.distributed.autoencoders.streaming_decode import StreamingDecodeState
from vllm_omni.diffusion.models.abot_world.fantasydecoder import (
    FantasyStreamingDecoder,
    FlashDecoder,
    FlashDecoderConfig,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture(scope="module")
def tiny_weights():
    cfg = FlashDecoderConfig(dim=32, depth=1, refinement_depth=1, num_heads=2, num_kv_heads=1, window_frames=1)
    with torch.random.fork_rng(devices=[]):
        weights = FlashDecoder(cfg).state_dict()
    generator = torch.Generator().manual_seed(117)
    for name, tensor in sorted(weights.items()):
        tensor.normal_(0, 0.08, generator=generator)
        if "norm" in name:
            tensor.add_(1)
    return {"model": vars(cfg), "training": {"latent_chunk_size": 3}}, weights


def save_checkpoint(path, tiny_weights, *, causal=False, chunk_size=None, **overrides):
    config, weights = tiny_weights
    model = {**config["model"], **overrides}
    training = {**config["training"], "latent_chunk_causal": causal}
    if chunk_size is not None:
        training["latent_chunk_size"] = chunk_size
    torch.save({"config": {"model": model, "training": training}, "model": weights}, path)
    return str(path)


@pytest.fixture
def decoder(tmp_path, tiny_weights):
    return FantasyStreamingDecoder(save_checkpoint(tmp_path / "model.pt", tiny_weights), torch.float32)


@pytest.mark.parametrize(
    ("causal", "reference"),
    [
        (
            False,
            [
                [0.108929, -0.255962, -0.095877, 0.240836],
                [0.002720, -0.032210, 0.183383, 0.239255],
                [-0.309986, 0.115534, 0.347298, 0.226957],
            ],
        ),
        (
            True,
            [
                [0.058200, -0.265935, -0.111012, 0.239690],
                [-0.061743, -0.066122, 0.223925, 0.240061],
                [-0.313586, 0.113958, 0.355013, 0.226948],
            ],
        ),
    ],
)
def test_cached_decode_matches_upstream(tmp_path, tiny_weights, causal, reference):
    """Final-frame RGB samples and per-chunk RMS from upstream d4a4f2d7 decode_to_pixel(use_cache=True)."""
    path = save_checkpoint(tmp_path / "model.pt", tiny_weights, causal=causal)
    decoder = FantasyStreamingDecoder(path, torch.float32)
    state = decoder.new_decode_state("reference")
    latents = torch.randn(1, 48, 7, 2, 3, generator=torch.Generator().manual_seed(43))
    whole = decoder.decoder(latents, latent_chunk_size=3, latent_chunk_causal=causal).clamp(-1, 1)
    outputs = []
    for block, frames, expected in zip(latents.split(3, dim=2), (9, 12, 4), reference, strict=True):
        video = decoder.decode_chunk(block, state)
        assert video.shape == (1, 3, frames, 32, 48)
        assert video.abs().max() <= 1
        outputs.append(video)
        samples = torch.cat((video[0, :, -1, 15, 17], video.square().mean().sqrt().view(1)))
        torch.testing.assert_close(samples, torch.tensor(expected), rtol=1e-4, atol=2e-6)
    torch.testing.assert_close(torch.cat(outputs, dim=2), whole, rtol=0, atol=0)


def test_interleaved_sessions_and_budget(decoder):
    z = torch.randn(1, 48, 6, 2, 2, generator=torch.Generator().manual_seed(42))
    streams = (z, -z)
    sessions = [decoder.new_decode_state(name) for name in ("a", "b")]
    expected = [decoder.decoder(stream, latent_chunk_size=3).clamp(-1, 1) for stream in streams]
    for i, (start, end) in enumerate(((0, 9), (9, 21))):
        for state, stream, whole in zip(sessions, streams, expected, strict=True):
            actual = decoder.decode_chunk(stream[:, :, i * 3 : i * 3 + 3], state)
            torch.testing.assert_close(actual, whole[:, :, start:end])

    a, b = sessions
    assert all(x.data_ptr() != y.data_ptr() for x, y in zip(a.feat_map, b.feat_map, strict=True))
    budget = 2 * 2 * (1 + 4) * (2 * 16 * 4 + 4 * 8)
    assert decoder.persistent_state_bytes(2, 2, torch.float32) == budget
    assert decoder.declared_state_bytes(height=32, width=32, dtype=torch.float32) == budget
    assert a.nbytes() == b.nbytes() == budget
    assert sum(t.untyped_storage().nbytes() for t in a.feat_map) == budget
    decoder.release(a)
    assert a.nbytes() == 0 and a.resolution is None and b.nbytes() == budget
    tail = z[:, :, :1, :, :1]
    restarted = decoder.decode_chunk(tail, a)
    assert restarted.shape == (1, 3, 1, 32, 16)
    torch.testing.assert_close(restarted, decoder.decode_chunk(tail, decoder.new_decode_state("fresh")))


@pytest.mark.parametrize("field", ["temporal_factor", "spatial_factor", "out_channels"])
def test_invalid_geometry(tmp_path, tiny_weights, field):
    path = save_checkpoint(tmp_path / "model.pt", tiny_weights, **{field: 2})
    with pytest.raises(ValueError):
        FantasyStreamingDecoder(path, torch.float32)


def test_invalid_input(decoder):
    with pytest.raises(ValueError, match="session_id"):
        decoder.new_decode_state("  ")
    state = decoder.new_decode_state("a")
    z = torch.zeros(1, 48, 3, 2, 2)
    with pytest.raises(ValueError, match="session state"):
        decoder.decode_chunk(z, StreamingDecodeState("wan"))
    with pytest.raises(ValueError, match="latents"):
        decoder.decode_chunk(z[:, :, :0], state)
    with pytest.raises(ValueError, match="latents"):
        decoder.decode_chunk(z.squeeze(0), state)
    with pytest.raises(ValueError, match="device"):
        decoder.decode_chunk(z.to("meta"), state)
    decoder.decode_chunk(z, state)
    with pytest.raises(ValueError, match="resolution"):
        decoder.decode_chunk(z[..., :1], state)


@pytest.mark.parametrize("length", [0, 4, 7, 12])
def test_invalid_cache_length(decoder, length):
    state = decoder.new_decode_state("a")
    z = torch.zeros(1, 48, 3, 2, 2)
    decoder.decode_chunk(z, state)
    state.feat_map = (state.feat_map * 2)[:length]
    with pytest.raises(ValueError, match="cache count"):
        decoder.decode_chunk(z, state)


@pytest.mark.parametrize("slot", [0, 1, 2, 3, 4, 5, 6, 7])
def test_missing_cache_tensor(decoder, slot):
    state = decoder.new_decode_state("a")
    z = torch.zeros(1, 48, 3, 2, 2)
    decoder.decode_chunk(z, state)
    state.feat_map[slot] = None
    with pytest.raises(ValueError, match="Incomplete"):
        decoder.decode_chunk(z, state)


def test_invalid_cache_device_dtype_and_shape(decoder):
    z = torch.zeros(1, 48, 3, 2, 2)

    state = decoder.new_decode_state("wrong-device")
    decoder.decode_chunk(z, state)
    state.feat_map[0] = state.feat_map[0].to("meta")
    with pytest.raises(ValueError, match="device"):
        decoder.decode_chunk(z, state)

    state = decoder.new_decode_state("wrong-dtype")
    decoder.decode_chunk(z, state)
    state.feat_map[0] = state.feat_map[0].to(torch.bfloat16)
    with pytest.raises(ValueError, match="dtype"):
        decoder.decode_chunk(z, state)

    state = decoder.new_decode_state("wrong-kv-shape")
    decoder.decode_chunk(z, state)
    state.feat_map[0] = state.feat_map[0][..., :4]
    with pytest.raises(ValueError, match="shape"):
        decoder.decode_chunk(z, state)

    state = decoder.new_decode_state("wrong-positions-shape")
    decoder.decode_chunk(z, state)
    state.feat_map[2] = state.feat_map[2][:1]
    with pytest.raises(ValueError, match="shape"):
        decoder.decode_chunk(z, state)


def test_decode_emits_partial_group_within_call(decoder):
    z = torch.randn(1, 48, 4, 1, 1, generator=torch.Generator().manual_seed(57))
    state = decoder.new_decode_state("with-tail")
    video = decoder.decode_chunk(z, state)
    sequential = decoder.new_decode_state("sequential")
    expected = torch.cat([decoder.decode_chunk(block, sequential) for block in z.split(3, dim=2)], dim=2)
    assert video.shape == (1, 3, 13, 16, 16)
    assert video.is_contiguous()
    torch.testing.assert_close(video, expected)
    assert state.frames_decoded == 4 and state.chunks_decoded == 1


def test_live_iris_arrivals_4_3_cadence(decoder):
    """Live Iris arrivals [4, 3] emit 13 then 12 frames via internal groups [3, 1, 3]."""
    z = torch.randn(1, 48, 7, 2, 3, generator=torch.Generator().manual_seed(43))
    live_state = decoder.new_decode_state("live-iris")
    arrivals = resolve_arrivals(z.shape[2], group_size=decoder.group_size)
    assert arrivals == [4, 3]
    assert internal_groups(arrivals, decoder.group_size) == [3, 1, 3]

    first, second = z.split(arrivals, dim=2)
    out_first = decoder.decode_chunk(first, live_state)
    assert out_first.shape == (1, 3, 13, 32, 48)
    assert live_state.frames_decoded == 4 and live_state.chunks_decoded == 1

    out_second = decoder.decode_chunk(second, live_state)
    assert out_second.shape == (1, 3, 12, 32, 48)
    assert live_state.frames_decoded == 7 and live_state.chunks_decoded == 2
    live_video = torch.cat((out_first, out_second), dim=2)

    # Immediate [4, 3] must be bit-identical to explicit [3, 1, 3] sequential groups.
    seq_state = decoder.new_decode_state("explicit-3-1-3")
    seq_video = torch.cat([decoder.decode_chunk(g, seq_state) for g in z.split((3, 1, 3), dim=2)], dim=2)
    torch.testing.assert_close(live_video, seq_video, rtol=0, atol=0)

    # Compared against aligned [3, 3, 1], frames 0..8 match exactly while frames 9+ differ
    # because noncausal attention within group 2 sees [L3] vs [L3, L4, L5].
    aligned_state = decoder.new_decode_state("aligned-3-3-1")
    aligned_video = torch.cat([decoder.decode_chunk(g, aligned_state) for g in z.split((3, 3, 1), dim=2)], dim=2)
    torch.testing.assert_close(live_video[:, :, :9], aligned_video[:, :, :9], rtol=0, atol=0)
    assert (live_video[:, :, 9:] - aligned_video[:, :, 9:]).abs().max().item() > 1e-2


def test_benchmark_resolve_arrivals():
    assert resolve_arrivals(7, group_size=3) == [4, 3]
    assert resolve_arrivals(25, group_size=3) == [4, 3, 3, 3, 3, 3, 3, 3]
    assert resolve_arrivals(6, group_size=3) == [3, 3]
    assert resolve_arrivals(7, group_size=3, aligned_groups=True) == [3, 3, 1]
    assert resolve_arrivals(7, group_size=3, arrivals=parse_arrivals("3,3,1")) == [3, 3, 1]
    assert internal_groups([4, 3], 3) == [3, 1, 3]
    # Serving AR block size (3) is independent from checkpoint attention group_size (e.g. 1).
    assert resolve_arrivals(7, group_size=1) == [4, 3]
    assert internal_groups(resolve_arrivals(7, group_size=1), 1) == [1, 1, 1, 1, 1, 1, 1]
    assert resolve_arrivals(7, group_size=1, aligned_groups=True) == [1, 1, 1, 1, 1, 1, 1]
    with pytest.raises(ValueError, match="block_size"):
        resolve_arrivals(7, group_size=1, block_size=0)
    with pytest.raises(ValueError, match="at least two arrivals"):
        resolve_arrivals(4, group_size=3)
    with pytest.raises(ValueError, match="sum to"):
        resolve_arrivals(7, group_size=3, arrivals=[4, 4])


def test_group_size_one_with_three_latent_ar_block_arrivals(tmp_path, tiny_weights):
    """group_size=1 checkpoint still receives live [4, 3] AR-block arrivals and decodes 1-latent groups."""
    path = save_checkpoint(tmp_path / "model_g1.pt", tiny_weights, chunk_size=1)
    decoder = FantasyStreamingDecoder(path, torch.float32)
    assert decoder.group_size == 1

    z = torch.randn(1, 48, 7, 2, 3, generator=torch.Generator().manual_seed(61))
    arrivals = resolve_arrivals(z.shape[2], group_size=decoder.group_size)
    assert arrivals == [4, 3]
    assert internal_groups(arrivals, decoder.group_size) == [1, 1, 1, 1, 1, 1, 1]

    state = decoder.new_decode_state("g1-live")
    first, second = z.split(arrivals, dim=2)
    out_first = decoder.decode_chunk(first, state)
    out_second = decoder.decode_chunk(second, state)
    assert out_first.shape == (1, 3, 13, 32, 48)
    assert out_second.shape == (1, 3, 12, 32, 48)
    assert state.frames_decoded == 7 and state.chunks_decoded == 2

    seq_state = decoder.new_decode_state("g1-seq")
    expected = torch.cat([decoder.decode_chunk(g, seq_state) for g in z.split(1, dim=2)], dim=2)
    torch.testing.assert_close(torch.cat((out_first, out_second), dim=2), expected, rtol=0, atol=0)


def test_benchmark_wan_preprocessing_retains_captured_dtype(monkeypatch, tmp_path):
    """load_decoder('wan') must denormalize in captured latent dtype before casting to target dtype."""
    gen = torch.Generator().manual_seed(123)
    z_fp32 = torch.randn(1, 48, 7, 2, 3, generator=gen, dtype=torch.float32)
    mean_vals = torch.randn(48, generator=gen, dtype=torch.float32).tolist()
    std_vals = (torch.rand(48, generator=gen, dtype=torch.float32) + 0.5).tolist()

    # Exact formula from ABotWorldCausalPipeline._vae_latent_stats + _decode_realtime_chunk:
    mean_fp32 = torch.as_tensor(mean_vals, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std_fp32 = torch.as_tensor(std_vals, dtype=torch.float32).view(1, -1, 1, 1, 1)
    expected_input = (z_fp32 * std_fp32 + mean_fp32).to(dtype=torch.bfloat16)

    stats = make_wan_stats(mean_vals, std_vals, device=z_fp32.device, dtype=z_fp32.dtype)
    assert torch.equal(prepare_wan_chunk(z_fp32, stats, torch.bfloat16), expected_input)

    # Verify load_decoder('wan') hands the exact same tensor to WanStreamingDecoder.decode_chunk.
    received: list[torch.Tensor] = []

    class FakeWanVAE:
        def __init__(self):
            self.config = SimpleNamespace(latents_mean=mean_vals, latents_std=std_vals)

        def eval(self):
            return self

        def to(self, device, dtype):
            return self

    class FakeWanStreamingDecoder:
        def __init__(self, vae):
            self.vae = vae

        def new_decode_state(self, session_id):
            return StreamingDecodeState(session_id)

        def decode_chunk(self, latent, state):
            received.append(latent.clone())
            return torch.zeros(1, 3, 1, 16, 16)

    import vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan as wan_mod
    import vllm_omni.diffusion.distributed.autoencoders.wan_streaming_decode as wan_stream_mod

    monkeypatch.setattr(wan_mod.OmniAutoencoderKLWan, "from_wan22_state_dict", staticmethod(lambda _: FakeWanVAE()))
    monkeypatch.setattr(wan_stream_mod, "WanStreamingDecoder", FakeWanStreamingDecoder)
    ckpt = tmp_path / "wan.pth"
    torch.save({}, ckpt)

    args = SimpleNamespace(wan_checkpoint=ckpt)
    start, budget = bench_mod.load_decoder(
        "wan", args, torch.bfloat16, torch.device("cpu"), (2, 3), latent_dtype=z_fp32.dtype
    )
    assert budget is None
    decode, _, release = start()
    decode(z_fp32)
    release()
    assert len(received) == 1
    assert received[0].dtype == torch.bfloat16
    assert torch.equal(received[0], expected_input)

    # Casting to BF16 before multiply/add produces ULP drift on the same tensor.
    wrong_stats = make_wan_stats(mean_vals, std_vals, device=z_fp32.device, dtype=torch.bfloat16)
    assert wrong_stats is not None
    wrong_input = z_fp32.to(torch.bfloat16) * wrong_stats[1] + wrong_stats[0]
    assert not torch.equal(wrong_input, expected_input)


@pytest.mark.parametrize("overrides", [{"latent_channels": 16}, {"temporal_layout": "h3"}])
def test_invalid_layout(tmp_path, tiny_weights, overrides):
    path = save_checkpoint(tmp_path / "model.pt", tiny_weights, **overrides)
    with pytest.raises(ValueError, match="48-channel Wan"):
        FantasyStreamingDecoder(path, torch.float32)


@pytest.mark.parametrize("bad_chunk_size", [0, -1, None, True])
def test_invalid_chunk_size(tmp_path, tiny_weights, bad_chunk_size):
    config, weights = tiny_weights
    path = tmp_path / "model.pt"
    torch.save({"config": {**config, "training": {"latent_chunk_size": bad_chunk_size}}, "model": weights}, path)
    with pytest.raises(ValueError, match="latent_chunk_size"):
        FantasyStreamingDecoder(str(path), torch.float32)


@pytest.mark.parametrize("overrides", [{"mlp_ratio": 0.0}, {"mlp_ratio": -1.0}, {"rope_theta": 0.0}])
def test_invalid_config_hyperparameters(overrides):
    with pytest.raises(ValueError):
        FlashDecoderConfig(dim=32, depth=1, refinement_depth=1, num_heads=2, num_kv_heads=1, **overrides)


def test_fantasydecoder_upstream_parity(tmp_path, tiny_weights):
    upstream = pytest.importorskip("abot_world.iris.fantasydecoder")
    path = save_checkpoint(tmp_path / "model.pt", tiny_weights)
    adapter = FantasyStreamingDecoder(path, torch.float32)
    reference = upstream.FantasyDecoder(path)
    state = adapter.new_decode_state("parity")
    latents = torch.randn(1, 48, 7, 2, 3, generator=torch.Generator().manual_seed(71))
    for group in latents.split(3, dim=2):
        expected = reference.decode_stream(group.transpose(1, 2), final=group.shape[2] < 3)
        torch.testing.assert_close(adapter.decode_chunk(group, state), expected.transpose(1, 2), rtol=0, atol=0)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local cache validation and upstream streaming parity."""

import pytest
import torch

from vllm_omni.diffusion.models.abot_world.fantasydecoder import (
    FantasyStreamingDecoder,
    FlashDecoder,
    FlashDecoderConfig,
)
from vllm_omni.diffusion.distributed.autoencoders.streaming_decode import StreamingDecodeState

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


def save_checkpoint(path, tiny_weights, *, causal=False, **overrides):
    config, weights = tiny_weights
    model = {**config["model"], **overrides}
    training = {**config["training"], "latent_chunk_causal": causal}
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


@pytest.mark.parametrize("slot", [0, 1, 2, 4, 5, 6])
def test_missing_cache_tensor(decoder, slot):
    state = decoder.new_decode_state("a")
    z = torch.zeros(1, 48, 3, 2, 2)
    decoder.decode_chunk(z, state)
    state.feat_map[slot] = None
    with pytest.raises(ValueError, match="Incomplete"):
        decoder.decode_chunk(z, state)


def test_decode_emits_partial_group_within_call(decoder):
    z = torch.randn(1, 48, 4, 1, 1, generator=torch.Generator().manual_seed(57))
    state = decoder.new_decode_state("with-tail")
    video = decoder.decode_chunk(z, state)
    sequential = decoder.new_decode_state("sequential")
    expected = torch.cat([decoder.decode_chunk(block, sequential) for block in z.split(3, dim=2)], dim=2)
    assert video.shape == (1, 3, 13, 16, 16)
    torch.testing.assert_close(video, expected)
    assert state.frames_decoded == 4 and state.chunks_decoded == 1


@pytest.mark.parametrize("overrides", [{"latent_channels": 16}, {"temporal_layout": "h3"}])
def test_invalid_layout(tmp_path, tiny_weights, overrides):
    path = save_checkpoint(tmp_path / "model.pt", tiny_weights, **overrides)
    with pytest.raises(ValueError, match="48-channel Wan"):
        FantasyStreamingDecoder(path, torch.float32)


def test_invalid_chunk_size(tmp_path, tiny_weights):
    config, weights = tiny_weights
    path = tmp_path / "model.pt"
    torch.save({"config": {**config, "training": {"latent_chunk_size": 0}}, "model": weights}, path)
    with pytest.raises(ValueError, match="latent_chunk_size"):
        FantasyStreamingDecoder(str(path), torch.float32)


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

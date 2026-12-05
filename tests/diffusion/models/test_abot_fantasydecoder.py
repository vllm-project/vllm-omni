import pytest
import torch

from vllm_omni.diffusion.models.abot_world.fantasydecoder import FantasyStreamingDecoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_fantasydecoder_interleaved_parity(tmp_path):
    fantasy = pytest.importorskip("abot_world.iris.fantasydecoder")
    from abot_world.iris.fantasydecoder.config import FlashDecoderConfig
    from abot_world.iris.fantasydecoder.model import FlashDecoder

    cfg = FlashDecoderConfig(dim=16, depth=1, refinement_depth=1, num_heads=2, num_kv_heads=1, window_frames=1)
    path = tmp_path / "model.pt"
    torch.save(
        {
            "config": {"model": cfg.to_dict(), "training": {"latent_chunk_size": 3}},
            "model": FlashDecoder(cfg).state_dict(),
        },
        path,
    )
    adapter = FantasyStreamingDecoder(str(path), torch.float32)
    reference = fantasy.FantasyDecoder(str(path))
    first = torch.randn(1, 48, 3, 2, 2)
    second = torch.randn_like(first)
    state = adapter.new_decode_state("first")
    for block, expected_frames in ((first, 9), (second, 12)):
        output = adapter.decode_chunk(block, state)
        expected = reference.decode_stream(block.transpose(1, 2))
        torch.testing.assert_close(output, expected.transpose(1, 2))
        assert output.shape[2] == expected_frames
        assert 0 < state.nbytes() <= adapter.persistent_state_bytes(2, 2, torch.float32)
        adapter.decode_chunk(second, adapter.new_decode_state("other"))
    adapter.release(state)
    assert state.nbytes() == 0
    tail = first[:, :, :1]
    reference.reset_streaming_state()
    torch.testing.assert_close(
        adapter.decode_chunk(tail, state), reference.decode_stream(tail.transpose(1, 2), final=True).transpose(1, 2)
    )

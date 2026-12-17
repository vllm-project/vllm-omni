# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for Ulysses full-span fallback when zero-size collectives are unsupported."""

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion import forward_context
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _FakeHookRegistry:
    """Minimal typed hook registry reporting whether the local SP prepare hook exists."""

    def __init__(self, hook_name: str) -> None:
        self._hook_name = hook_name
        self._hook = object()

    def get_hook(self, name: str) -> object | None:
        return self._hook if name == self._hook_name else None


def _mock_strict_ulysses(monkeypatch: pytest.MonkeyPatch, *, world_size: int, rank: int) -> None:
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_ulysses_mode", lambda **kwargs: "strict")
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_ulysses_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_ring_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_allgather_parallel_world_size", lambda: 1)


def _set_zero_size_collectives(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    monkeypatch.setattr(h3.current_omni_platform, "supports_zero_size_collectives", lambda: supported)


def _make_stub_model(*, hooks_applied: bool = True) -> h3.MiniMaxH3DiTModel:
    model = object.__new__(h3.MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    model.local_sp_prepare = nn.Identity()
    if hooks_applied:
        model.local_sp_prepare._hook_registry = _FakeHookRegistry(h3._LOCAL_SP_PREPARE_HOOK)
    return model


def test_platform_supports_zero_size_collectives_by_default():
    assert OmniPlatform.supports_zero_size_collectives() is True


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("supported", [True, False])
def test_rope_local_span_follows_zero_size_collectives_flag(monkeypatch, world_size, supported):
    _set_zero_size_collectives(monkeypatch, supported)
    model = _make_stub_model(hooks_applied=True)
    seq_len = 16
    chunk = seq_len // world_size

    for rank in range(world_size):
        _mock_strict_ulysses(monkeypatch, world_size=world_size, rank=rank)
        expected = (rank * chunk, chunk) if supported else (0, seq_len)
        assert model._rope_local_span(seq_len) == expected
        assert h3._sequence_parallel_local_span(seq_len, hooks_applied=True) == expected


@pytest.mark.parametrize("world_size", [2, 4])
def test_embed_avoids_zero_row_projections_when_zero_size_collectives_unsupported(monkeypatch, world_size):
    class _RecordingProjection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen_rows: list[int] = []

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            self.seen_rows.append(int(x.shape[0]))
            return x, None

    class _IdentityRefiner(nn.Module):
        def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
            del kwargs
            return x

    model = _make_stub_model(hooks_applied=True)
    model.hidden_size = 2
    model.video_patch_proj = _RecordingProjection()
    model.audio_patch_proj = _RecordingProjection()
    model.condition_proj = _RecordingProjection()
    model.token_refiner = _IdentityRefiner()
    model.time_embedder = nn.Identity()

    seq_len = 16
    text_pos = torch.arange(0, 2, dtype=torch.long)
    img_pos = torch.arange(2, 14, dtype=torch.long)
    audio_pos = torch.arange(14, 16, dtype=torch.long)
    embed_kwargs = {
        "x": torch.zeros(1, seq_len, 2, dtype=torch.float32),
        "audio_x": torch.zeros(1, seq_len, 2, dtype=torch.float32),
        "text_embeddings_selected": torch.zeros(2, 2, dtype=torch.bfloat16),
        "unique_timesteps": torch.tensor([0.5], dtype=torch.float32),
        "img_pos": img_pos,
        "audio_pos": audio_pos,
        "text_pos": text_pos,
        "refiner_cu_seqlens": torch.tensor([0, 2, 2], dtype=torch.int32),
        "refiner_max_seqlen": 2,
        "seq_len": seq_len,
        "device": torch.device("cpu"),
    }

    _set_zero_size_collectives(monkeypatch, True)
    _mock_strict_ulysses(monkeypatch, world_size=world_size, rank=0)
    local_span = model._rope_local_span(seq_len)
    assert local_span == (0, seq_len // world_size)
    model._embed(local_span=local_span, **embed_kwargs)
    assert model.audio_patch_proj.seen_rows == [0]

    model.video_patch_proj.seen_rows.clear()
    model.audio_patch_proj.seen_rows.clear()
    _set_zero_size_collectives(monkeypatch, False)
    for rank in (0, world_size - 1):
        _mock_strict_ulysses(monkeypatch, world_size=world_size, rank=rank)
        span = model._rope_local_span(seq_len)
        assert span == (0, seq_len)
        decoder_input, _ = model._embed(local_span=span, **embed_kwargs)
        assert decoder_input.shape == (seq_len, model.hidden_size)
    assert model.video_patch_proj.seen_rows == [12, 12]
    assert model.audio_patch_proj.seen_rows == [2, 2]


@pytest.mark.parametrize("supported", [True, False])
def test_prepare_rope_table_span_follows_zero_size_collectives_flag(monkeypatch, supported):
    class _FakeRope(nn.Module):
        def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
            freqs_half = position_ids[0].float()
            return torch.cat((freqs_half, freqs_half), dim=-1)

    _set_zero_size_collectives(monkeypatch, supported)
    _mock_strict_ulysses(monkeypatch, world_size=4, rank=1)
    model = _make_stub_model(hooks_applied=True)
    model.arch = h3.MiniMaxH3DiTArchConfig(rope_inv_freq_len=1)
    model.rope = _FakeRope()

    position_ids = torch.arange(16 * 3, dtype=torch.long).reshape(1, 16, 3)
    table = model.prepare_rope_table(position_ids, seq_len=16)

    expected_positions = position_ids[:, 4:8] if supported else position_ids
    expected = h3._build_rope_table(model.rope(expected_positions))
    assert table.shape == ((4, 6) if supported else (16, 6))
    assert torch.equal(table, expected)

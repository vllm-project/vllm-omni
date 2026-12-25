# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for OmniPlatform.prefers_precomputed_rope_table in MiniMax-H3 denoise_loop."""

import pytest
import torch

from tests.diffusion.models.minimax_h3.h3_denoise_helpers import make_branch
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3 import denoise_loop
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import minimax_h3_denoise_loop
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _set_denoise_platform(monkeypatch: pytest.MonkeyPatch, *, prefer_rope: bool) -> None:
    monkeypatch.setattr(denoise_loop.current_omni_platform, "prefers_precomputed_rope_table", lambda: prefer_rope)


@pytest.mark.cpu
def test_platform_defaults_for_precomputed_rope_table():
    assert OmniPlatform.prefers_precomputed_rope_table() is False


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_npu_platform_overrides_precomputed_rope_table():
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.platform import NPUOmniPlatform

    assert NPUOmniPlatform.prefers_precomputed_rope_table() is True


@pytest.mark.cpu
@pytest.mark.parametrize("prefer_rope", [False, True])
@pytest.mark.parametrize("with_keep_steps", [False, True])
def test_denoise_loop_precomputes_rope_table_per_platform_flag(monkeypatch, prefer_rope, with_keep_steps):
    _set_denoise_platform(monkeypatch, prefer_rope=prefer_rope)
    positive = make_branch(video_targets=2, video_cond=2 if with_keep_steps else 0, audio_targets=1)
    base = make_branch(video_targets=2, video_cond=1, audio_targets=1) if with_keep_steps else None

    class _Model:
        def __init__(self) -> None:
            self.prepared_seq_lens: list[int] = []
            self.seen_rope_tables: list[torch.Tensor | None] = []

        def prepare_rope_table(self, img_position_ids: torch.Tensor, *, seq_len: int) -> torch.Tensor:
            del img_position_ids
            self.prepared_seq_lens.append(seq_len)
            return torch.zeros(seq_len, 6, dtype=torch.bfloat16)

        def __call__(self, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
            self.seen_rope_tables.append(kwargs.get("rope_table"))
            n_vid = kwargs["img_pos_info"]["position_ids"].shape[0]
            n_aud = kwargs["audio_pos_info"]["position_ids"].shape[0]
            return torch.zeros(n_vid, 96), torch.zeros(n_aud, 32)

    model = _Model()
    minimax_h3_denoise_loop(
        model=model,
        positive=positive,
        initial_video_rows=torch.zeros(positive.img_pos.shape[0], 96),
        initial_audio_rows=torch.zeros(positive.audio_pos.shape[0], 32),
        keyframe_cond_rows=torch.zeros(2, 96) if with_keep_steps else None,
        sigmas_video=[1.0, 0.6, 0.2, 0.0],
        sigmas_audio=[1.0, 0.7, 0.3, 0.0],
        device=torch.device("cpu"),
        base=base,
        keep_steps=1 if with_keep_steps else None,
        base_cond_rows=torch.zeros(1, 96) if with_keep_steps else None,
    )

    assert len(model.seen_rope_tables) == 3
    if prefer_rope:
        expected_seq_lens = [positive.seq_len, base.seq_len] if base is not None else [positive.seq_len]
        assert model.prepared_seq_lens == expected_seq_lens
        assert all(table is not None for table in model.seen_rope_tables)
        assert model.seen_rope_tables[0] is positive.static_kwargs["rope_table"]
        if base is not None:
            assert model.seen_rope_tables[1] is base.static_kwargs["rope_table"]
            assert model.seen_rope_tables[2] is base.static_kwargs["rope_table"]
        else:
            assert model.seen_rope_tables[1] is positive.static_kwargs["rope_table"]
    else:
        assert model.prepared_seq_lens == []
        assert all(table is None for table in model.seen_rope_tables)
